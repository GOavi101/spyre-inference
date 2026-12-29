# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_runner import sort_batch_req_ids

from spyre_inference.v1.spec_decode.adaptive import (
    HostAcceptanceEstimator,
    HostAdaptiveVerification,
    assign_draft_budget,
    build_cost_tables,
    device_confidence_features,
    device_draft_acceptance,
    draft_confidence_features,
    inverse_temperature,
)


def test_features_match_a_float64_reference():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(6, 300, generator=g) * 4
    logits[1] = -torch.inf
    logits[1, :3] = 2.0  # three tokens tied for the max, nothing else
    logits[2] = -torch.inf
    logits[2, 7] = 0.0  # one-hot: no complement mass
    temperature = torch.tensor([0.0, 0.7, 1.0, 1.3, 0.0, 2.0])
    got = draft_confidence_features(logits, temperature)

    scaled = logits.double() / torch.where(temperature > 0, temperature, 1.0).double()[:, None]
    m = scaled.amax(-1, keepdim=True)
    complement = torch.exp(scaled - m).sum(-1) - 1.0
    want = (-torch.log(complement)).clamp(-40, 40)
    torch.testing.assert_close(got, want.float(), rtol=1e-4, atol=1e-4)
    assert got[1] == pytest.approx(-np.log(2.0), abs=1e-5)
    assert got[2] == 40.0


@pytest.mark.parametrize("padding", [0, 64])
def test_device_features_match_the_host_reference(padding):
    # The compiled Spyre function's math, run on CPU tensors as float16 logits.
    g = torch.Generator().manual_seed(2)
    vocab = 300
    logits = (torch.randn(8, vocab, generator=g) * 4).half()
    logits[1, :3] = 30.0  # three tokens tied for the max
    logits[2] = -60000.0
    logits[2, 7] = 0.0  # one-hot: the rest underflows
    logits[3, 5] = 30.0  # confident: complement mass below fp32 epsilon of 1
    temperature = torch.tensor([0.0, 0.7, 1.0, 1.0, 0.0, 2.0, 0.6, 0.6])
    padded = torch.cat((logits, torch.full((8, padding), 1e4).half()), dim=-1)
    got = device_confidence_features(padded, inverse_temperature(temperature)[:, None], vocab)
    want = draft_confidence_features(logits.float(), temperature)
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-3)
    assert got[2] == 40.0
    assert 15 < got[3] < 20  # about -log(2.8e-8), not the clamp


def test_device_acceptance_matches_the_host_prediction():
    # Spyre's fused function, run on CPU tensors: same features and predictions as the
    # host path, with the estimator's coefficients laid out per draft row.
    steps, reqs = 4, 3
    est = HostAcceptanceEstimator(reqs, steps)
    est.slope.fill_(0.8)
    est.intercepts.copy_(torch.tensor([0.5, 0.1, -0.3, -0.9]))
    block = steps + 1
    logits = (torch.randn(reqs * block, 300, generator=torch.Generator().manual_seed(3)) * 4).half()
    inv_temp = torch.ones(reqs * block, 1)
    slope, intercept = est.row_coefficients(reqs, block)
    scored = device_draft_acceptance(logits, inv_temp, slope, intercept, 300)
    features, probs = scored.view(2, reqs, block)[:, :, 1:]

    want_features = draft_confidence_features(logits.float(), torch.zeros(reqs * block))
    torch.testing.assert_close(features, want_features.view(reqs, block)[:, 1:])
    host = torch.zeros(reqs, steps)
    est.predict(features, torch.arange(reqs), host)
    on_card = torch.zeros(reqs, steps)
    est.predict(features, torch.arange(reqs), on_card, probs)
    torch.testing.assert_close(on_card, host)


def test_row_coefficients_track_refits():
    est = _estimator(num_reqs=2, steps=3)
    slope, intercept = est.row_coefficients(2, 4)
    assert slope.tolist() == [0.0, 0.5, 0.5, 0.5] * 2
    torch.testing.assert_close(intercept, torch.tensor([0.0, -0.2, -0.2, -0.2] * 2))
    version = est.version
    for _ in range(est.REFIT_INTERVAL):
        est.step(torch.arange(2), torch.full((2,), 4), torch.zeros(2))
    assert est.version == version + 1


def test_inverse_temperature_leaves_greedy_rows_unscaled():
    got = inverse_temperature(torch.tensor([0.0, -1.0, 0.5, 2.0]))
    torch.testing.assert_close(got, torch.tensor([1.0, 1.0, 2.0, 0.5]))


def _features(num_reqs, steps, seed=1):
    logits = torch.randn(num_reqs * steps, 50, generator=torch.Generator().manual_seed(seed))
    return draft_confidence_features(logits, torch.ones(num_reqs * steps)).view(num_reqs, steps)


def _estimator(num_reqs=4, steps=5):
    est = HostAcceptanceEstimator(num_reqs, steps)
    est.predict(_features(num_reqs, steps), torch.arange(num_reqs), torch.zeros(num_reqs, steps))
    return est


def test_predict_skips_padded_rows():
    est = HostAcceptanceEstimator(4, 3)
    confidence = torch.full((4, 3), 7.0)
    est.predict(_features(2, 3), torch.tensor([2, -1]), confidence)
    assert (confidence[0] < 1).all() and (confidence[1:] == 7.0).all()
    assert est.predictions[2].ne(0).all() and est.predictions[3].eq(0).all()


def test_step_grades_the_accepted_prefix_and_first_rejection():
    est = _estimator()
    # Two accepted (+ bonus) then a rejection; three accepted out of three admitted.
    est.step(torch.tensor([0, 2]), torch.tensor([3, 4]), torch.tensor([1, 0]))
    assert est.counts.tolist() == [2.0, 2.0, 2.0, 0.0, 0.0]
    pred = est.predictions
    resid0 = (1 - pred[0, :2]).tolist() + [-pred[0, 2].item()]
    resid2 = (1 - pred[2, :3]).tolist()
    want = [resid0[0] + resid2[0], resid0[1] + resid2[1], resid0[2] + resid2[2], 0, 0]
    torch.testing.assert_close(est.grad[:, 1], torch.tensor(want, dtype=torch.float32))


def test_refit_without_observations_keeps_the_coefficients():
    est = _estimator()
    slope, intercepts = est.slope.clone(), est.intercepts.clone()
    est._refit()
    torch.testing.assert_close(est.slope, slope)
    torch.testing.assert_close(est.intercepts, intercepts)


@pytest.mark.parametrize("accept", [True, False])
def test_refit_moves_intercepts_toward_the_outcomes(accept):
    est = _estimator()
    before = est.intercepts.clone()
    idx = torch.arange(4)
    num_sampled = torch.full((4,), 6 if accept else 1)
    num_rejected = torch.full((4,), 0 if accept else 5)
    for _ in range(est.REFIT_INTERVAL):
        est.step(idx, num_sampled, num_rejected)
    moved = est.intercepts - before
    # A rejected first draft leaves the later positions unobserved.
    assert (moved > 0).all() if accept else (moved[0] < 0 and (moved[1:] == 0).all())
    assert est.counts.sum() == 0  # the round was cleared


def test_refit_ignores_non_finite_steps():
    # An infinite gradient would pass a NaN-only check (w + inf >= 0) and, through
    # nan_to_num, push an intercept to the float32 maximum; upstream masks both.
    est = _estimator()
    slope, intercepts = est.slope.clone(), est.intercepts.clone()
    est.counts.fill_(10.0)
    est.info[:, 2] = 1.0
    est.grad[0, 0] = float("inf")
    est.grad[1, 1] = float("inf")
    est._refit()
    torch.testing.assert_close(est.slope, slope)
    assert est.intercepts[1] == intercepts[1]
    assert torch.isfinite(est.intercepts).all()


def _ranked(confidences, scheduled, budget):
    survival = np.cumprod(confidences.astype(np.float32), axis=1, dtype=np.float32)
    slots = [
        (-survival[r, s], r, s) for r in range(len(scheduled)) for s in range(int(scheduled[r]))
    ]
    admitted = np.zeros(len(scheduled), dtype=np.int32)
    for _, r, _ in sorted(slots)[:budget]:
        admitted[r] += 1
    return admitted


@pytest.mark.parametrize("seed", range(20))
def test_budget_admits_the_best_slots_with_ties_in_request_order(seed):
    rng = np.random.default_rng(seed)
    num_reqs, steps = rng.integers(1, 6), rng.integers(1, 9)
    confidences = rng.choice([0.25, 0.5, 0.9, 1.0], size=(num_reqs, steps)).astype(np.float32)
    scheduled = rng.integers(0, steps + 1, size=num_reqs).astype(np.int32)
    for budget in range(int(scheduled.sum()) + 2):
        got = assign_draft_budget(confidences, scheduled, budget)
        np.testing.assert_array_equal(got, _ranked(confidences, scheduled, budget))
        assert (got <= scheduled).all()


def test_cost_tables_are_step_functions_of_the_padded_size():
    draft, verify = build_cost_tables(
        [(1, 2.0), (2, 3.0), (4, 5.0)], [(16, 10.0), (64, 30.0)], 4, 80
    )
    assert draft.tolist() == [2.0, 2.0, 3.0, 5.0, 5.0]
    assert verify[0] == verify[16] == 10.0
    assert verify[17] == verify[64] == 30.0
    assert verify[80] == pytest.approx(30.0 + 16 * 20.0 / 48)


def _manager(cost_tables=None, steps=7, max_reqs=4, tp_group=None):
    req_states = NS(
        num_speculative_steps=steps,
        max_num_reqs=max_reqs,
        max_num_batched_tokens=256,
        req_id_to_index={"a": 2, "b": 0, "c": 3, "p": 1},
        num_computed_tokens_np=np.full(max_reqs, 100),
        prefill_len=NS(np=np.full(max_reqs, 10)),
    )
    manager = HostAdaptiveVerification(
        req_states,
        torch.zeros(max_reqs + 1, dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=10_000,
        decode_query_len=steps + 1,
        sort_batch_req_ids=sort_batch_req_ids,
        tp_group=tp_group,
    )
    if cost_tables is not None:
        manager.set_cost_curves(*cost_tables)
    return manager


def _step(manager, confidences):
    manager.record_confidences(
        torch.tensor(confidences, dtype=torch.float32),
        NS(num_reqs=3, idx_mapping_np=np.array([2, 0, 3])),
    )
    # Scheduler order; the runner sorts verification requests first.
    num_tokens = {"p": 20, "a": 8, "b": 8, "c": 4}
    drafts = {"a": [1] * 7, "b": [1] * 7, "c": [1] * 3}
    total = manager.get_num_tokens(num_tokens, drafts)
    req_ids = sort_batch_req_ids(num_tokens, drafts, 8)
    scheduled = np.array([len(drafts.get(r, ())) for r in req_ids], dtype=np.int32)
    lengths, cu_np = manager.compact_batch(
        scheduled,
        np.array([num_tokens[r] for r in req_ids], dtype=np.int32),
        np.zeros(5, dtype=np.int32),
    )
    cu, _, num_drafts, admitted_on_device = manager.reallocate_drafts(req_ids, torch.tensor([]))
    assert admitted_on_device is None
    np.testing.assert_array_equal(cu.numpy(), cu_np)
    assert total == lengths.sum()
    return dict(zip(req_ids, lengths.tolist(), strict=True)), num_drafts


def test_without_cost_tables_every_draft_is_verified():
    lengths, num_drafts = _step(_manager(), np.full((3, 7), 0.5))
    assert lengths == {"a": 8, "b": 8, "c": 4, "p": 20}
    assert num_drafts == 17


def test_budget_stops_at_a_bucket_edge_and_favors_confident_requests():
    # Verifying past 32 tokens doubles the step; draft cost is flat.
    costs = ([(1, 1.0), (4, 1.0)], [(32, 10.0), (64, 20.0), (256, 80.0)])
    confidences = np.array([[0.95] * 7, [0.3] * 7, [0.95] * 7])  # a, b, c by slot 2, 0, 3
    lengths, num_drafts = _step(_manager(costs), confidences)
    # 20 prefill + 3 bonus tokens leave 9 draft slots under 32: a's and c's outrank b's.
    assert num_drafts == 9
    assert lengths["p"] == 20 and lengths["b"] == 1
    assert lengths["a"] + lengths["c"] == 2 + 9
    assert sum(lengths.values()) == 32


@pytest.mark.parametrize("confidence", [0.5, 1e-30, 0.0])
def test_flat_costs_admit_every_draft_that_fits_the_bucket(confidence):
    # A lone decode whose drafts fit the same bucket as the bare token (bs1 at warmup's
    # 1/16/64 sizes): even with no hope of acceptance, verifying them costs nothing.
    costs = ([(1, 5.0)], [(1, 117.0), (16, 116.0), (64, 125.0)])
    manager = _manager(costs, steps=15, max_reqs=1)
    manager.req_states.req_id_to_index = {"a": 0}
    manager.record_confidences(
        torch.full((1, 15), confidence), NS(num_reqs=1, idx_mapping_np=np.array([0]))
    )
    assert manager.get_num_tokens({"a": 16}, {"a": [1] * 15}) == 16
    np.testing.assert_array_equal(manager._admitted, [15])


class _RankZero:
    """A TP group whose rank 0 decided ``decision``; records what this rank offered."""

    def __init__(self, decision):
        self.decision = np.asarray(decision, dtype=np.int32)
        self.offered = []

    def broadcast_object(self, obj, src):
        assert src == 0
        self.offered.append(obj)
        return self.decision


def test_every_tp_rank_takes_rank_zeros_admission():
    # This rank's costs admit 9 drafts (the bucket-edge case above); rank 0's tables
    # admitted a different split, which every rank must run so their steps line up.
    costs = ([(1, 1.0), (4, 1.0)], [(32, 10.0), (64, 20.0), (256, 80.0)])
    confidences = np.array([[0.95] * 7, [0.3] * 7, [0.95] * 7])
    group = _RankZero([7, 7, 3, 0])  # sorted order: a, b, c, then the prefill p
    lengths, num_drafts = _step(_manager(costs, tp_group=group), confidences)
    assert group.offered[0].sum() == 9
    assert num_drafts == 17
    assert lengths == {"a": 8, "b": 8, "c": 4, "p": 20}

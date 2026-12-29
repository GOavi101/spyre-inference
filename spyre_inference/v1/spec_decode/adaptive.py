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

"""Adaptive verification decided on the host (upstream:
vllm/v1/worker/gpu/spec_decode/{adaptive_verification,acceptance_estimator}.py).

Upstream picks the draft budget on the host but splits it across requests on the GPU,
so attention sees only upper bounds of the query lengths, and it prices steps by
replaying CUDA graphs. MRV2's "device" here is the host, so the split happens with the
budget and every length is exact; step costs come from timed warmup runs.
"""

from collections.abc import Callable, Sequence
from statistics import median
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.states import RequestState

# Mirrors vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py.
_MAX_LOG_ODDS = 40.0
_INIT_SLOPE = 0.5
_INIT_BIAS = -0.2


def draft_confidence_features(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor:
    """logit(max q) of each draft row's distribution: -log(sum over z != argmax e^(z-m*)).

    ``logits`` is [rows, vocab] (pre-temperature) and ``temperature`` [rows]; rows with
    temperature 0 draft greedily and are left unscaled, as upstream's
    _local_max_sumexp_kernel does. One copy of the max is excluded by value rather than
    subtracted afterwards, which would cancel catastrophically for a confident drafter.
    """
    temp = temperature.to(torch.float32)
    temp = torch.where(temp > 0, temp, torch.ones_like(temp))
    scaled = logits.to(torch.float32) / temp[:, None]
    row_max = scaled.amax(dim=-1, keepdim=True)
    is_max = scaled == row_max
    excl = torch.where(is_max, 0.0, torch.exp(scaled - row_max)).sum(dim=-1)
    # Add the other tied maxima as (count - 1): adding count first rounds a small excl away.
    excl = excl + (is_max.sum(dim=-1).to(torch.float32) - 1.0)
    # An all -inf row holds no tokens: upstream contributes no mass, giving +inf, clamped.
    excl = torch.where(row_max.squeeze(-1) > float("-inf"), excl, torch.zeros_like(excl))
    return (-torch.log(excl)).clamp(-_MAX_LOG_ODDS, _MAX_LOG_ODDS)


def device_confidence_features(
    logits: torch.Tensor, inv_temperature: torch.Tensor, vocab_size: int
) -> torch.Tensor:
    """draft_confidence_features for Spyre, compiled: ``logits`` [rows, padded vocab] in
    float16, ``inv_temperature`` [rows, 1] in float32 (1 for greedy rows).

    Upcasts before exp so the excluded sum keeps float32 accuracy. A row whose other
    tokens all underflow is floored rather than sent through log(0); either way it
    clamps to the maximum log-odds.
    """
    if logits.shape[-1] != vocab_size:
        logits = logits[:, :vocab_size]
    scaled = logits.float() * inv_temperature
    row_max = torch.amax(scaled, dim=-1, keepdim=True)
    is_max = scaled == row_max
    excl = torch.where(is_max, 0.0, torch.exp(scaled - row_max)).sum(dim=-1)
    excl = excl + (torch.where(is_max, 1.0, 0.0).sum(dim=-1) - 1.0)
    return (-torch.log(excl.clamp(min=1e-30))).clamp(-_MAX_LOG_ODDS, _MAX_LOG_ODDS)


def device_draft_acceptance(
    logits: torch.Tensor,
    inv_temperature: torch.Tensor,
    row_slope: torch.Tensor,
    row_intercept: torch.Tensor,
    vocab_size: int,
) -> torch.Tensor:
    """Feature and predicted acceptance per draft row, compiled for Spyre: [2, rows].

    ``row_slope`` and ``row_intercept`` are [rows] float32, the estimator's coefficients
    laid out by row (HostAcceptanceEstimator.row_coefficients).
    """
    feature = device_confidence_features(logits, inv_temperature, vocab_size)
    return torch.stack((feature, torch.sigmoid(row_slope * feature + row_intercept)))


def inverse_temperature(temperature: torch.Tensor) -> torch.Tensor:
    """Per-row 1/T, with greedy rows (T <= 0) left unscaled."""
    temperature = temperature.to(torch.float32)
    return torch.where(temperature > 0, 1.0 / temperature.clamp(min=1e-6), 1.0)


class HostAcceptanceEstimator:
    """OnlineAcceptanceEstimator on host tensors: a logistic model of per-position
    acceptance from logit(max q), refit by damped Newton-IRLS every REFIT_INTERVAL steps.

    Same lifecycle as upstream: ``step`` grades the previous drafts before ``predict``
    overwrites their features.
    """

    REFIT_INTERVAL = 100
    DAMPING_OBSERVATIONS = 50.0
    L2 = 1e-3

    def __init__(self, max_num_reqs: int, num_speculative_steps: int) -> None:
        self.num_speculative_steps = num_speculative_steps
        self._steps_since_refit = 0
        # Bumped by each refit, so copies of the coefficients on Spyre know to refresh.
        self.version = 0
        self.slope = torch.full((1,), _INIT_SLOPE, dtype=torch.float32)
        self.intercepts = torch.full((num_speculative_steps,), _INIT_BIAS, dtype=torch.float32)
        self.features = torch.zeros(max_num_reqs, num_speculative_steps, dtype=torch.float32)
        self.predictions = torch.zeros(max_num_reqs, num_speculative_steps, dtype=torch.float32)
        # Per position: [a_k, b_k, c_k] of the X^T W X arrowhead and [g0_k, g1_k] of X^T r.
        self.info = torch.zeros(num_speculative_steps, 3, dtype=torch.float32)
        self.grad = torch.zeros(num_speculative_steps, 2, dtype=torch.float32)
        self.counts = torch.zeros(num_speculative_steps, dtype=torch.float32)

    def predict(
        self,
        features: torch.Tensor,
        req_state_idx: torch.Tensor,
        confidence_probs: torch.Tensor,
        probs: torch.Tensor | None = None,
    ) -> None:
        """Score one draft block from its [num_reqs, num_steps] confidence features, or
        take ``probs`` already predicted from them on Spyre.

        Writes features and predictions by request state, and the confidences the
        verification budget reads by batch position, as _predict_kernel does with a
        per-token step.
        """
        num_reqs, num_steps = features.shape
        assert num_steps == self.num_speculative_steps
        # Warmup's dummy drafts carry -1, like upstream's padded rows; skip them.
        valid = req_state_idx >= 0
        req_state_idx = req_state_idx[valid]
        feature = features[valid].to(torch.float32)
        if probs is None:
            prob = torch.sigmoid(self.slope * feature + self.intercepts)
        else:
            prob = probs[valid].to(torch.float32)
        self.features[req_state_idx] = feature
        self.predictions[req_state_idx] = prob
        confidence_probs[:num_reqs][valid] = prob

    def step(
        self, idx_mapping: torch.Tensor, num_sampled: torch.Tensor, num_rejected: torch.Tensor
    ) -> None:
        """_accumulate_kernel: fold the target's verdict on the last drafts into the
        round's IRLS statistics, then refit every REFIT_INTERVAL steps."""
        num_reqs = idx_mapping.shape[0]
        if num_reqs:
            idx = idx_mapping.long()
            num_accepted = (num_sampled[:num_reqs].long() - 1).clamp(min=0)
            num_admitted = num_accepted + num_rejected[:num_reqs].long()
            steps = torch.arange(self.num_speculative_steps)
            observed = (steps[None] <= num_accepted[:, None]) & (
                steps[None] < num_admitted[:, None]
            )
            label = (steps[None] < num_accepted[:, None]).to(torch.float32)
            feature = self.features[idx]
            pred = self.predictions[idx]
            w = torch.where(observed, pred * (1.0 - pred), 0.0)
            resid = torch.where(observed, label - pred, 0.0)
            self.info += torch.stack(
                ((w * feature * feature).sum(0), (w * feature).sum(0), w.sum(0)), dim=-1
            )
            self.grad += torch.stack(((resid * feature).sum(0), resid.sum(0)), dim=-1)
            self.counts += observed.to(torch.float32).sum(0)

        self._steps_since_refit += 1
        if self._steps_since_refit >= self.REFIT_INTERVAL:
            self._steps_since_refit = 0
            self._refit()

    def warmup(self) -> None:
        """Drop warmup statistics; a refit on zeroed statistics changes nothing."""
        self._clear_round()
        self._steps_since_refit = 0

    def _clear_round(self) -> None:
        self.info.zero_()
        self.grad.zero_()
        self.counts.zero_()

    def row_coefficients(self, num_reqs: int, block: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Slope and intercept per draft row of a [num_reqs, block] block, row 0 of each
        block being the anchor (no draft; zeros)."""
        assert block == self.num_speculative_steps + 1
        zero = torch.zeros(1)
        slope = torch.cat((zero, self.slope.expand(self.num_speculative_steps))).repeat(num_reqs)
        intercept = torch.cat((zero, self.intercepts)).repeat(num_reqs)
        return slope, intercept

    def _refit(self) -> None:
        """_refit_kernel: one damped Newton step on the arrowhead system
        (X^T W X + l2 I) d = X^T (Y - P) for the shared slope and per-position intercepts."""
        a_k, b_k, c_k = self.info.unbind(-1)
        c_k = c_k + self.L2
        a = a_k.sum() + self.L2
        g0_k, g1_k = self.grad.unbind(-1)
        g0 = g0_k.sum()
        n = self.counts
        w = self.slope[0]

        step_w = (g0 - (b_k * g1_k / c_k).sum()) / (a - (b_k * b_k / c_k).sum())
        total_n = n.sum()
        step_w = step_w * total_n / (total_n + self.DAMPING_OBSERVATIONS)
        # Non-finite steps, not only NaN: w + inf >= 0 would pass a NaN check alone.
        if not torch.isfinite(step_w) or w + step_w < 0:
            step_w = torch.zeros_like(step_w)
        self.slope[0] = w + step_w

        step_bias = (g1_k - b_k * step_w) / c_k
        step_bias = step_bias * n / (n + self.DAMPING_OBSERVATIONS)
        self.intercepts += torch.where(torch.isfinite(step_bias), step_bias, 0.0)
        logger.debug(
            "Adaptive verification refit on %d observations: slope %.3f, intercepts %s",
            int(total_n),
            self.slope.item(),
            [round(v, 2) for v in self.intercepts.tolist()],
        )
        self.version += 1
        self._clear_round()


def assign_draft_budget(
    confidences: np.ndarray, scheduled_drafts: np.ndarray, draft_budget: int
) -> np.ndarray:
    """Admitted drafts per request: the globally best ``draft_budget`` slots by survival.

    Matches upstream's _assign_draft_token_budget_kernel: survival is the float32 running
    product of each request's confidences, slots past a request's scheduled drafts are
    ineligible, and slots tied at the threshold go to earlier requests first. Survival
    never increases along a request, so the admitted slots are a prefix of each.
    """
    num_reqs, num_steps = confidences.shape
    total = int(scheduled_drafts.sum())
    if draft_budget >= total:
        return scheduled_drafts.astype(np.int32, copy=True)
    if draft_budget <= 0:
        return np.zeros(num_reqs, dtype=np.int32)
    survival = np.cumprod(confidences.astype(np.float32), axis=1, dtype=np.float32)
    eligible = np.arange(num_steps)[None, :] < scheduled_drafts[:, None]
    scores = np.where(eligible, survival, np.float32(-1.0))
    threshold = np.sort(scores, axis=None)[::-1][draft_budget - 1]
    num_above = (scores > threshold).sum(axis=1)
    num_tied = (scores == threshold).sum(axis=1)
    ties_left = draft_budget - int(num_above.sum())
    tied_before = np.cumsum(num_tied) - num_tied
    num_taken = np.minimum(num_tied, np.maximum(ties_left - tied_before, 0))
    return (num_above + num_taken).astype(np.int32)


def build_cost_tables(
    draft_curve: Sequence[tuple[int, float]],
    verify_curve: Sequence[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-request-count draft costs and per-token-count verify costs, in ms.

    Spyre pads every step up to a compiled size, so cost is a step function of the padded
    size up to the largest profiled point, as upstream's tables are below the CUDA-graph
    limit. Past it, costs extend linearly from the last two points.
    """

    def table(limit: int, curve: Sequence[tuple[int, float]]) -> np.ndarray:
        xs, ys = np.asarray(sorted(curve), dtype=np.float64).T
        ys = np.maximum.accumulate(ys)
        values = np.arange(limit + 1)
        result = ys[np.minimum(np.searchsorted(xs, values, side="left"), len(xs) - 1)]
        if len(xs) > 1:
            after = values > xs[-1]
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
            result[after] = ys[-1] + slope * (values[after] - xs[-1])
        return result

    if not draft_curve or not verify_curve:
        raise RuntimeError(
            "Spyre adaptive verification could not profile step costs; unset "
            "SPYRE_ADAPTIVE_VERIFICATION to verify every draft."
        )
    return (
        np.maximum(table(max_num_reqs, draft_curve), 0.0),
        np.maximum(table(max_batch_tokens, verify_curve), 1e-6),
    )


def time_ms(fn: Callable[[], object], fence: Callable[[], None], repeats: int = 3) -> float:
    """Median wall time of ``fn`` in ms, fenced so queued Spyre work counts.

    The first call is dropped: it may compile or populate caches."""
    fn()
    samples = []
    for _ in range(repeats):
        fence()
        start = perf_counter()
        fn()
        fence()
        samples.append((perf_counter() - start) * 1e3)
    return float(median(samples))


class HostAdaptiveVerification:
    """AdaptiveVerificationManager's runner interface, decided entirely on the host.

    The runner calls, per step with drafts: ``get_num_tokens`` (the trimmed token count,
    which buckets the step), ``compact_batch`` (CPU lengths) and ``reallocate_drafts``
    (the query_start_loc and cu_num_logits it computes from). Here the first fixes every
    request's admission, so the CPU lengths are exact and the attention metadata needs no
    device-decided lengths.
    """

    def __init__(
        self,
        req_states: "RequestState",
        query_start_loc: torch.Tensor,
        num_bonus_tokens: int,
        max_total_logits: int,
        decode_query_len: int,
        sort_batch_req_ids: Callable[[dict[str, int], dict[str, list[int]], int], list[str]],
        tp_group: Any = None,
    ) -> None:
        self.req_states = req_states
        self.query_start_loc = query_start_loc
        self.num_bonus_tokens = num_bonus_tokens
        self.num_speculative_steps = req_states.num_speculative_steps
        self._max_total_logits = max_total_logits
        self._decode_query_len = decode_query_len
        self._sort_batch_req_ids = sort_batch_req_ids
        # Under tensor parallelism, the group whose rank 0 decides the admissions for every
        # rank: each rank times its own cost tables, so ranks could otherwise pick different
        # step sizes (upstream broadcasts its budget and capacities the same way).
        self._tp_group = tp_group
        # Latest per-slot acceptance estimates, by request state. New requests start at
        # 1.0 (no evidence yet), as upstream's do.
        self.confidences = np.ones(
            (req_states.max_num_reqs, self.num_speculative_steps), dtype=np.float32
        )
        self.cost_tables: tuple[np.ndarray, np.ndarray] | None = None
        # Set by get_num_tokens for this step's compact_batch and reallocate_drafts.
        self._scheduled: np.ndarray | None = None
        self._admitted: np.ndarray | None = None
        self._cu_num_logits = torch.zeros_like(query_start_loc)

    def set_cost_curves(
        self, draft_curve: Sequence[tuple[int, float]], verify_curve: Sequence[tuple[int, float]]
    ) -> None:
        self.cost_tables = build_cost_tables(
            draft_curve,
            verify_curve,
            self.req_states.max_num_reqs,
            self.req_states.max_num_batched_tokens,
        )

    def add_request(self, req_idx: int) -> None:
        self.confidences[req_idx] = 1.0

    def record_confidences(self, confidence_probs: torch.Tensor, input_batch: "InputBatch") -> None:
        num_reqs = input_batch.num_reqs
        self.confidences[input_batch.idx_mapping_np[:num_reqs]] = confidence_probs[
            :num_reqs
        ].numpy()

    def choose_draft_budget(
        self,
        slots: np.ndarray,
        scheduled_drafts: np.ndarray,
        num_non_draft_tokens: np.ndarray,
    ) -> int:
        """The draft count maximizing expected accepted tokens per ms (upstream's rule).

        Without cost tables (before warmup profiles them) every draft is admitted."""
        max_budget = min(
            int(scheduled_drafts.sum()),
            max(0, self._max_total_logits - len(slots) * self.num_bonus_tokens),
        )
        if self.cost_tables is None:
            return max_budget
        survival = np.cumprod(self.confidences[slots].astype(np.float64), axis=1)
        valid = np.arange(self.num_speculative_steps)[None, :] < scheduled_drafts[:, None]
        scores = np.sort(survival[valid])[::-1][:max_budget]
        # Requests that sample this step: the bonus token counts as accepted.
        num_sampling = np.count_nonzero(
            self.req_states.num_computed_tokens_np[slots] + num_non_draft_tokens
            >= self.req_states.prefill_len.np[slots]
        )
        expected = np.concatenate(([num_sampling], num_sampling + np.cumsum(scores)))
        draft_cost, verify_cost = self.cost_tables
        base = int(num_non_draft_tokens.sum())
        costs = draft_cost[len(slots)] + verify_cost[base : base + max_budget + 1]
        # Steps pad to compiled buckets, so drafts that fit the bucket are free and ties
        # are common: take the largest best budget. Upstream's argmax takes the smallest,
        # which, once survival underflows, admits nothing and so never observes again.
        ratio = expected / costs
        return int(np.flatnonzero(ratio >= ratio.max())[-1])

    def get_num_tokens(
        self, num_tokens_per_req: dict[str, int], draft_tokens: dict[str, list[int]]
    ) -> int:
        # The runner's own batch order, so the per-request arrays line up in compact_batch.
        req_ids = self._sort_batch_req_ids(num_tokens_per_req, draft_tokens, self._decode_query_len)
        num_reqs = len(req_ids)
        scheduled_tokens = np.fromiter(
            map(num_tokens_per_req.__getitem__, req_ids), dtype=np.int32, count=num_reqs
        )
        scheduled_drafts = np.fromiter(
            (len(draft_tokens.get(r, ())) for r in req_ids), dtype=np.int32, count=num_reqs
        )
        slots = np.fromiter(
            map(self.req_states.req_id_to_index.__getitem__, req_ids), dtype=np.intp, count=num_reqs
        )
        num_non_draft_tokens = scheduled_tokens - scheduled_drafts
        budget = self.choose_draft_budget(slots, scheduled_drafts, num_non_draft_tokens)
        admitted = assign_draft_budget(self.confidences[slots], scheduled_drafts, budget)
        if self._tp_group is not None:
            admitted = self._tp_group.broadcast_object(admitted, src=0)
        self._scheduled = scheduled_drafts
        self._admitted = admitted
        return int(num_non_draft_tokens.sum()) + int(admitted.sum())

    def compact_batch(
        self,
        num_draft_tokens_per_req: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        cu_num_logits_np: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact per-request lengths and logits offsets for the admitted drafts."""
        assert self._admitted is not None and self._scheduled is not None
        if not np.array_equal(num_draft_tokens_per_req, self._scheduled):
            raise RuntimeError(
                "Spyre adaptive verification computed its admissions for a different batch "
                "order than the runner's"
            )
        admitted = self._admitted
        num_tokens = num_scheduled_tokens - num_draft_tokens_per_req + admitted
        cu_num_logits = np.zeros(len(admitted) + 1, dtype=cu_num_logits_np.dtype)
        np.cumsum(admitted + self.num_bonus_tokens, out=cu_num_logits[1:])
        return num_tokens, cu_num_logits

    def reallocate_drafts(
        self, req_ids: list[str], idx_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, int, None]:
        """The runner already wrote query_start_loc from compact_batch's exact lengths;
        publish the matching cu_num_logits. ``None`` says the host counts are exact."""
        assert self._admitted is not None
        admitted, self._admitted, self._scheduled = self._admitted, None, None
        num_reqs = len(req_ids)
        cu = self._cu_num_logits
        cu[0] = 0
        cu[1 : num_reqs + 1] = torch.from_numpy(
            np.cumsum(admitted + self.num_bonus_tokens, dtype=np.int64)
        ).to(cu.dtype)
        return cu[: num_reqs + 1], self.query_start_loc, int(admitted.sum()), None

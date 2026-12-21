# RFC: Adaptive draft verification for DFlash/XPress on Spyre

| Field | Value |
|---|---|
| Status | Draft |
| Authors | [@GOavi101](https://github.com/GOavi101) |
| Created | 2026-12-21 |
| Updated | 2026-12-21 |
| Branch | [`GOavi101:feat/spyre-adaptive-verification`](https://github.com/GOavi101/spyre-inference/tree/feat/spyre-adaptive-verification) |
| Related | vLLM [adaptive verification](https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/) (`vllm/v1/worker/gpu/spec_decode/{adaptive_verification,acceptance_estimator}.py`); [#1917](https://github.com/torch-spyre/spyre-inference/pull/1917) (DFly-style drafting); [#1238](https://github.com/torch-spyre/spyre-inference/issues/1238); torch-spyre [#5841](https://github.com/torch-spyre/torch-spyre/issues/5841) (topk/sort epic) |

## 1. Summary

vLLM 0.34 can verify only the draft tokens that are worth their cost (`enable_adaptive_verification`).
It predicts, per draft position, how likely the target is to accept the token. It then admits the
best draft slots up to the budget that maximizes expected accepted tokens per millisecond. Upstream's
implementation needs CUDA graphs and Triton kernels, so Spyre rejects it today.

This RFC proposes a Spyre port behind `SPYRE_ADAPTIVE_VERIFICATION=1`, off by default:

- the budget decision runs on the host, before the step, so every query length the attention
  metadata sees is exact;
- the acceptance feature and prediction are computed on Spyre from the draft logits, so two FP32
  values per draft row return to the host;
- step costs come from timing the compiled buckets at warmup instead of replaying CUDA graphs.

The port is complete and validated on Qwen3-8B with the XPress-b16 drafter. On today's bucket set it
reaches near parity (−2.0% output throughput at batch size 1, within noise at batch size 4), not a
gain. §7 explains why and what would turn it into one. The ask is to merge it as opt-in
infrastructure, so that it is ready when the cost curve it depends on changes.

## 2. Motivation

DFlash/XPress drafts a whole block per step: 15 draft tokens plus the anchor for the Qwen3 and
Gemma 4 XPress checkpoints. The target verifies every draft, even ones the drafter itself is unsure
of. On GPUs, verify cost grows with token count, so dropping a low-confidence tail saves time.
Upstream reports gains on exactly this workload.

On Spyre the same question applies whenever a step is near a bucket boundary: admitting one draft
fewer can keep a step in a smaller compiled size. Without the feature there is no way to make that
trade, and users who set upstream's flag get a validation error.

## 3. Background: upstream's design and why it does not run here

Upstream splits the work in two:

| Part | Upstream | Blocker on Spyre |
|---|---|---|
| Acceptance feature, `logit(max q)` per draft row | Triton `_local_max_sumexp_kernel` | No Triton on Spyre |
| Online logistic estimator (accumulate, refit) | Triton `_accumulate_kernel`, `_refit_kernel` | No Triton on Spyre |
| Draft budget (how many drafts in total) | Host | — |
| Split of the budget across requests | GPU kernel; attention sees only upper bounds of query lengths | Spyre attention metadata needs exact lengths on the host |
| Step cost model | Replays captured CUDA graphs at each size | No CUDA graphs; Spyre pads to compiled buckets |

The plugin's MRV2 runner already treats the host as MRV2's "device"
([ADR 0007](../adr/0007-runner-on-host-model-on-spyre.md),
[ADR 0008](../adr/0008-host-side-sampling-in-native-kernels.md)). So the natural port decides
everything on the host and sends only the numerically heavy part, the feature over the vocabulary,
to the card.

## 4. Design

### 4.1 Overview

```text
draft forward (Spyre) ──► draft logits [reqs, 16, vocab] stay on Spyre
                           │
                           ├─► XPress proposal (unchanged)
                           │
                           └─► compiled device_draft_acceptance (Spyre, FP32)
                                 feature = logit(max q) per row
                                 prob    = sigmoid(slope · feature + intercept_k)
                                 ──► [2, rows] to host

host, next step:
  estimator.step(verdicts)          # grade last drafts, refit every 100 steps
  choose_draft_budget(...)          # argmax expected tokens / ms over cost tables
  assign_draft_budget(...)          # best slots by survival = cumprod(prob)
  compact_batch / reallocate_drafts # exact per-request lengths for attention
```

### 4.2 Acceptance feature, on Spyre

For each draft row, `feature = -log(Σ_{z ≠ argmax} exp(z − max))`: the log-odds of the drafter's top
token, the same feature upstream's estimator uses. Temperature-0 rows are left unscaled, as upstream
does.

`device_confidence_features` computes it in FP32 from the FP16 logits, under one
`torch.compile(fullgraph=True, dynamic=False)` graph per padded draft batch width. Warmup compiles
every width, and `compile_guard` watches the graph so no shape compiles while serving.

The top token is excluded by value (`where(is_max, 0, exp(...))`) and any other tied maxima are added
back as `count − 1`. Adding `count` first and subtracting 1 cancels catastrophically for a confident
drafter: the small complement rounds away, and the feature saturates at the ±40 clamp. A unit test
pins this down.

Measured on the card: 0.63–0.83 ms per step, with a maximum error of 3.5e-4 against the host
reference. The same computation on the host, after copying the logits, cost 6.6–16 ms.

### 4.3 Online estimator

`HostAcceptanceEstimator` mirrors upstream's `OnlineAcceptanceEstimator`:

- a logistic model with one shared slope and one intercept per draft position, starting at upstream's
  defaults (slope 0.5, intercept −0.2);
- `step` folds the target's verdict on the previous drafts into IRLS statistics (an arrowhead
  `XᵀWX` and `Xᵀr` per position);
- every 100 steps, one damped Newton step (damping 50 observations, L2 1e-3) refits the
  coefficients, and `version` is bumped.

The prediction `sigmoid(slope · feature + intercept)` runs on Spyre with the feature. The
coefficients are uploaded only when `(version, padded width)` changes. Accumulating and refitting
stay on the host: they touch `[max_num_reqs, 15]` floats and cost about 0.03 ms.

### 4.4 Budget decision, on the host

`HostAdaptiveVerification` implements the runner interface upstream's `AdaptiveVerificationManager`
exposes (`get_num_tokens`, `compact_batch`, `reallocate_drafts`), so `prepare_inputs` drives it
unchanged.

1. **Budget.** `choose_draft_budget` computes the expected accepted tokens for each budget `b`: the
   bonus token of every sampling request, plus the top `b` survival scores, where survival is the
   cumulative product of a request's per-position predictions. It picks the `b` maximizing
   expected tokens per ms of `draft_cost[num_reqs] + verify_cost[base_tokens + b]`.
2. **Split.** `assign_draft_budget` admits the globally best `b` slots by survival, with ties going
   to earlier requests, matching `_assign_draft_token_budget_kernel`. Survival never increases
   along a request, so each request keeps a prefix of its drafts.
3. **Exact lengths.** The admission is fixed before the step, so `compact_batch` returns exact
   per-request token counts and logits offsets. Attention sees no upper bounds.

**Tie-break: one Spyre-specific departure.** Spyre's costs are flat within a bucket, so many
budgets tie on the ratio. Upstream's `argmax` takes the smallest. Once survival underflows, that
admits zero drafts, the estimator observes nothing, and it never recovers. In the first benchmark
this cost −44% throughput at batch size 1. The port takes the largest of the tied budgets.

### 4.5 Step costs from warmup

`_profile_step_costs` times one forward at each compiled token size (median of 3 after a discarded
first call, fenced on Spyre), and one draft batch at each padded draft width. `build_cost_tables`
turns those points into a non-decreasing step function over the padded size, extended linearly past
the largest point. Verification is timed without attention, as warmup runs it. At the short contexts
Spyre speculates over, projections and the FFN dominate a step.

### 4.6 Integration points

| File | Change |
|---|---|
| `spyre_inference/v1/spec_decode/adaptive.py` | New: feature, estimator, budget, cost tables, manager |
| `spyre_inference/v1/worker/spyre/spec_decode.py` | Estimator and compiled acceptance graph on `SpyreDFlashSpeculator`; `_predict_acceptance` after each draft |
| `spyre_inference/models/qwen3_dflash.py` | Keeps the draft logits on Spyre as `last_draft_logits` |
| `spyre_inference/v1/worker/spyre/model_runner.py` | Installs `HostAdaptiveVerification` as `adaptive_verification` |
| `spyre_inference/v1/worker/spyre/warmup.py` | Times step costs after the buckets compile |
| `spyre_inference/platform.py` | Rejects upstream's flag with a pointer to ours; rejects ours with a non-DFlash method |
| `spyre_inference/envs.py`, `docs/user_guide/speculative_decoding.md` | Flag and user docs |

No upstream vLLM patch is needed.

### 4.7 What is upstream and what is Spyre-specific

| Upstream behaviour, kept | Spyre-specific |
|---|---|
| Feature definition, logistic model, IRLS refit, its constants | Feature and prediction compiled for Spyre in FP32; cancellation-safe tie handling |
| Expected-tokens-per-ms budget rule | Largest-budget tie-break for flat bucket costs |
| Survival-ordered slot assignment and its tie order | Assignment on the host with exact lengths, instead of upper bounds on the GPU |
| New requests start at confidence 1.0 | Cost tables from timed warmup buckets, instead of CUDA-graph replay |

## 5. Configuration

| Setting | Effect |
|---|---|
| `SPYRE_ADAPTIVE_VERIFICATION=1` | Enables the port. With no speculation it is a no-op; with a method other than `dflash` startup fails. |
| `speculative_config.enable_adaptive_verification=true` | Rejected, with a message pointing at the flag above. |

The feature adds no compiled shapes to the target. It adds one small graph per padded draft batch
width, which warmup compiles.

## 6. Results so far

Qwen3-8B with `UIUC-SSAIL/Qwen3-8B-XPress-b16` (15 speculative tokens, `xpress_topc` 128), TP 1,
FP16, max model length 512, random prompts of 256 ± 50% input and 128 output tokens, 100 prompts,
warm compile cache. The flag-off leg is the same build with the flag unset. Each leg ran once.

| Version | Change | Batch size 1 output throughput vs flag off | Batch size 4 |
|---|---|---:|---|
| v1 | Port as upstream (smallest-budget tie-break) | −44% | — |
| v2 | Largest-budget tie-break | −3.2% | Within noise |
| v3 | Feature on Spyre instead of the host | −2.0% | Within noise |

v3 cut the per-step overhead from 6.7 ms to 2.6 ms. The remaining gap is that overhead, plus 35 extra
steps (4,210 vs 4,175) where noisy cost ties admitted fewer drafts than necessary. The on-card
prediction (§4.3) landed after v3 and has not been benchmarked yet.

The unit tests (37 cases, on CPU) cover:

- the feature against a float64 reference, and the Spyre graph against the host, with and without
  vocab padding, including a confident row that the cancellation bug would saturate;
- prediction matching between Spyre and the host;
- grading of the accepted prefix, and refits that move the intercepts toward the outcomes;
- budget assignment and its tie order;
- cost tables, including flat buckets;
- coefficient refresh after a refit.

The e2e quality test `tests/e2e/test_xpress_v2.py -m model_quality` passes with the flag set and
the compile guard on. Qwen3 and Gemma 4 passed with the host feature; Qwen3 passed again with the
feature on Spyre.

## 7. Why there is no gain yet, and what would change that

Measured verify cost at batch size 1 is 117 / 116 / 125 ms at 1 / 16 / 64 tokens. At batch size 4 it
is 117–128 ms up to 128 tokens. One step of drafts (16 tokens per request) never crosses into a much
more expensive bucket, so the best budget is almost always "all drafts". The feature then pays only
its overhead. Adaptive verification earns time only when dropping drafts moves a step down to a
cheaper bucket, which needs one of:

1. **A steeper cost curve**: larger batches, longer contexts where attention grows with query
   length, or bigger models. None were measured here.
2. **Finer buckets near the decode size**, so that trimming has a cheaper size to land in.
3. **Less fixed per-step cost in the drafter.** XPress copies the full draft logits to the host as
   FP32 for the argmax and top-128 shortlist: 5.5–6.9 ms per step at batch size 1 and 25–42 ms at
   batch size 4. Moving the shortlist onto Spyre is a separate XPress change. It would also let this
   feature read the refined shortlist scores instead of the initial logits (§9).

torch-spyre now has what item 3 needs. As of 2026-12-20, torch-spyre main has merged:

- staggered-input topk, sort and argmax: #6793, which fixed the scrambled FP16→FP32 rows we
  measured;
- multi-pass topk for k > 128: #5780;
- int64 topk indices, which lift the FP16 topk limit: #7327;
- chunked topk for a few long rows, 12.1 → 4.5 ms for one row of 131,072 at k = 128: #7346.

spyre-inference main's pin (`18bcf25`) includes #6793 and #5780 but not #7327 or #7346.

## 8. Alternatives considered

| Alternative | Why not |
|---|---|
| Learned confidence head | The Qwen3 and Gemma 4 XPress checkpoints ship none; there is nothing to load. |
| Suffix or n-gram acceptance statistics | Upstream's adaptive verification does not use them, and they need no device work to evaluate later. |
| Upstream's device-side split with upper-bound lengths | Spyre attention metadata is built on the host and needs exact lengths. |
| Feature on the host from the copied logits | 6.6–16 ms per step; replaced by the on-card graph (0.63–0.83 ms). |
| Copying logits as FP16 and widening on the host | Slower: 7.17 vs 5.80 ms at batch size 1, 89.95 vs 25.09 ms at batch size 4. |
| Device FP32 top-128 on the old pin (`af3ec04`) | Slower at batch size 1 (17.9 vs 6.55 ms), 40% index mismatch, and dbo-opt failed at batch size 4 (`Immediate value out of boundary`). Revisit on a pin with #6793, #7327 and #7346. |

## 9. Open questions

1. **Noise tolerance in the budget.** Should the budget take the largest `b` with ratio ≥ (1 − ε) ×
   max, for ε ≈ 1%? Timing noise between nearly flat buckets currently admits fewer drafts than
   necessary on some steps.
2. **Skip when there is nothing to save.** When no smaller compiled bucket is reachable from the
   scheduled token count, should the step skip the estimator and admit everything? That would make
   the feature free on the common path.
3. **Feature source for XPress.** The feature reads the drafter's initial logits, not the refined
   shortlist scores that pick the proposed token. Should it move to the refined scores once the
   shortlist runs on Spyre?
4. **Profiling with attention.** Verify costs are timed without attention. Is that accurate enough at
   longer contexts, or should profiling include a representative attention call?

## 10. Acceptance criteria

- Flag off: no change in behaviour, compiled shapes or startup time.
- Flag on:
  - e2e quality tests pass for Qwen3 and Gemma 4 with no compiles while serving;
  - the unit tests in `tests/spec_decode/test_adaptive_verification.py` pass;
  - output throughput is within run-to-run noise of flag off at batch sizes 1 and 4 on the
    configuration in §6.
- Startup logs the profiled draft and verify costs.

A net throughput gain is not an acceptance criterion for this RFC. It depends on the follow-ups
in §7.

## 11. Implementation plan

1. **This RFC's PR**: the port behind the flag, as on the branch above: host decision, on-card
   feature and prediction, warmup costs, docs and tests.
2. **Budget refinements**: the answers to §9 questions 1 and 2, with a benchmark.
3. **XPress device shortlist** (separate PR): argmax and top-128 on Spyre once the torch-spyre pin
   includes #7327 and #7346, removing the full-logits copy. It is benchmarked with the flag off and
   on.
4. **Wider evaluation**: batch sizes above 4, contexts above 512, and Gemma 4 throughput.

## 12. References

- vLLM adaptive verification:
  <https://docs.vllm.ai/en/latest/features/speculative_decoding/adaptive_verification/>
- Upstream sources: `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`,
  `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py` (vLLM 0.34)
- [ADR 0004: every compiled shape known at startup](../adr/0004-every-compiled-shape-known-at-startup.md)
- [ADR 0007: runner on host, model on Spyre](../adr/0007-runner-on-host-model-on-spyre.md)
- [ADR 0008: host-side sampling in native kernels](../adr/0008-host-side-sampling-in-native-kernels.md)
- User guide: [speculative decoding, adaptive verification](../../user_guide/speculative_decoding.md#adaptive-verification)
- torch-spyre: #5780, #5847/#7327, #5856/#6793, #6685/#6848, #7346

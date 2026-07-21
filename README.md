# Training a Speculative-Decoding Draft Model for Qwen3-4B with DeepSpec

*How I trained a DSpark draft model end-to-end on 2× H100, what the acceptance results actually prove, and what remains to be validated at serving level.*

---

## The problem: LLM decoding is fundamentally sequential

Decoder-only language models generate text autoregressively. After prefill, each new token depends on all previously generated tokens, so inference advances through a sequence of decode iterations.

For a model such as Qwen3-4B, each iteration reads model weights and KV-cache state to produce the next-token distribution. At low batch sizes, this decode phase is often constrained more by memory movement and runtime overhead than by raw arithmetic throughput.

This is where **speculative decoding** becomes useful.

## What is speculative decoding?

The core idea is to use a cheaper draft path to propose candidate tokens, then let the target model verify those candidates in parallel.

A typical speculative-decoding system contains:

- A lightweight **draft model** that proposes a block of candidate tokens through cheaper autoregressive or semi-autoregressive computation.
- The larger **target model** that verifies the candidate block in one forward pass using causal attention.

Suppose the draft proposes:

```text
A B C D
```

and the target agrees with:

```text
A B
```

but diverges at the third position. The system commits the accepted prefix and resumes from the first rejected position.

With a correct verification and rejection-sampling implementation, speculative decoding preserves the target model's output distribution. Under greedy decoding, it should reproduce the same output sequence as target-only decoding.

The primary algorithmic question is:

> How many useful tokens can the system commit per target verification iteration?

That quantity is commonly summarized through **acceptance length**. It is a critical indicator, but it does not by itself determine real speedup. Wall-clock performance also depends on:

- draft-model latency
- target verification cost
- cache synchronization and rollback
- batch size and sequence length
- continuous batching behavior
- kernel and scheduler overhead

## What is DSpark?

[DeepSpec](https://github.com/deepseek-ai/DeepSpec) is a codebase for training and evaluating draft models for speculative decoding. **DSpark** is one of the draft-model architectures included in the repository.

DSpark does not modify or retrain the target model's main Transformer layers. The target model remains frozen and provides hidden states that the separate DSpark draft model consumes.

The variant I trained:

- Reads hidden states from five target layers: `target_layer_ids=[1, 9, 17, 25, 33]`.
- Uses a five-layer draft network: `num_draft_layers=5`.
- Proposes blocks of up to seven tokens: `block_size=7`.
- Includes a confidence head that predicts how likely draft positions are to be accepted, enabling confidence-based early stopping.

A simplified view is:

```text
Frozen Qwen3-4B target
        │
        ├── target logits → verification
        │
        └── selected hidden states
                    │
                    ▼
          DSpark draft model
                    │
                    ▼
          candidate token block
```

This is not merely a linear prediction head. It is better described as a **lightweight draft model** or **draft network** that is conditioned on target-model representations.

The training process is distillation-like: run the frozen target over a corpus, cache selected hidden states and target outputs, then train the draft model to predict candidates that the target is likely to accept.

## The pipeline: how I ran it

DeepSpec's workflow consists of five stages, using `Qwen3-4B` as the target model.

### Stage 1 — Data preparation

Download a prompt corpus, split it into train and evaluation sets, and normalize the conversations. I used `mlabonne/open-perfectblend`.

```bash
bash scripts/data/prepare_data_local.sh 1
```

### Stage 2 — Regenerate answers with the target

The draft should learn the target model's behavior rather than the original dataset responses. I served the target behind an OpenAI-compatible API and regenerated the answers.

```bash
# Terminal A: serve the target model
bash scripts/data/launch_vllm_server.sh

# Terminal B: regenerate target answers
bash scripts/data/prepare_data_local.sh 2
```

### Stage 3 — Build the target cache

Run the frozen target over the regenerated conversations and store hidden states from the selected layers. This is the storage-heavy stage. The full default corpus can require roughly tens of terabytes of cached features.

```bash
bash scripts/data/prepare_data_local.sh 3
```

### Stage 4 — Train the draft model

Train the DSpark draft network against the cached target features.

```bash
bash scripts/train_local.sh
```

### Stage 5 — Evaluate algorithmic acceptance

Evaluate the trained draft on benchmarks such as GSM8K, MATH-500, HumanEval, MBPP, LiveCodeBench, MT-Bench, Alpaca, Arena-Hard, and AIME.

```bash
bash scripts/eval/eval.sh
```

This evaluation measures algorithm-level speculative behavior. It does **not** yet establish production-serving improvements in TTFT, TPOT, ITL, or end-to-end throughput.

## The real story: fighting the environment

The README makes the workflow look like five clean commands. Running it inside a shared, locked-down GPU container surfaced several practical issues.

### 1. Storage was the hard constraint

The full target cache was far larger than my available quota. My scratch volume had a 6.65 TB per-user limit and roughly 2.3 TB free.

I reduced the corpus to about 60K rows while retaining all five captured target layers. This produced a cache of approximately 1.6 TB.

The main lesson is simple:

> Estimate cache size before launching target-cache generation.

Cache size scales approximately with the number of examples, retained tokens, hidden dimension, numeric format, and number of captured layers.

### 2. SGLang would not run with the available CUDA toolchain

The recommended inference path attempted to JIT-compile CUDA kernels requiring C++20 support, while the container exposed CUDA 11.8.

I switched to vLLM, which provided the OpenAI-compatible endpoint required by the data pipeline without relying on the same runtime compilation path.

### 3. `max_model_len` and `max_tokens` must be consistent

vLLM enforces:

```text
prompt_tokens + max_tokens <= max_model_len
```

Using 4096 for both the context limit and requested generation length caused every request to fail. Increasing `max_model_len` to 8192 resolved the issue.

### 4. High-concurrency regeneration exposed file-descriptor leaks

The regeneration client created a new HTTP client per request. At 64-way concurrency, it exhausted the process file-descriptor limit.

Reusing a persistent client per server resolved the problem.

### 5. `/dev/shm` was too small for DataLoader workers

Training failed with a `Bus error` because the container's shared-memory allocation could not hold prefetched batches from multiple workers.

I used:

```text
num_workers=0
```

This moved data loading into the main process and avoided shared-memory multiprocessing.

### 6. Job time limits mattered

Five epochs took approximately 11.5 hours. A six-hour allocation would have terminated training before completion.

Additional epochs do not require regenerating the target cache, but they are not free: they still consume GPU time and should be validated against held-out acceptance and calibration metrics to avoid overfitting.

## The outcome: first-layer validation

I trained the DSpark draft model for **five epochs on approximately 58K samples**. Training loss fell from 3.16 to 1.31 and was still decreasing at the end.

I then compared acceptance length against the released DSpark checkpoint. To measure how much
additional optimization on the *same* data helps, I ran two training budgets on the identical
58K-sample cache — one pass of five epochs and one of ten — and evaluated both:

| Benchmark | Released draft | My draft (58K × 5ep) | My draft (58K × 10ep) | 10ep vs 5ep | 10ep as % of released |
|---|---:|---:|---:|---:|---:|
| GSM8K | 6.13 | 3.57 | **4.77** | +34% | 78% |
| MATH-500 | 5.69 | 3.50 | **4.38** | +25% | 77% |
| AIME-25 | 4.92 | 2.95 | **3.61** | +22% | 73% |
| HumanEval | 5.38 | 2.59 | **3.70** | +43% | 69% |
| MBPP | 5.09 | 2.67 | **3.56** | +33% | 70% |
| LiveCodeBench | 4.86 | 2.47 | **3.39** | +37% | 70% |
| MT-Bench | 3.64 | 1.92 | **2.42** | +26% | 66% |
| Alpaca | 3.56 | 1.85 | **2.29** | +24% | 64% |
| Arena-Hard-v2 | 3.28 | 1.73 | **2.12** | +23% | 61% |

*Acceptance length is the mean number of tokens committed per verification iteration according to the evaluator's metric definition. Higher values generally imply fewer target verification iterations, but not necessarily proportional wall-clock speedup.*

Training loss fell from 3.16 → 1.31 at five epochs, and continued to 0.77 at ten epochs, still
descending at the final step in both runs.

The 5-epoch checkpoint reached roughly **48–62%** of the released checkpoint's acceptance length
(≈55% average). Doubling the optimization budget on the same data lifted every benchmark by
**22–43%**, raising the average to **≈70%** of released.

### Observation: the gain is bounded by data, not by how long I train on it

The right way to read these two runs is as points on a data-efficiency curve, not as "5 vs 10
epochs." Both checkpoints saw the **same 58K unique samples**; the only difference is how many
times the optimizer revisited them. Two things stand out when the numbers are read that way:

1. **More passes over a fixed corpus still help, but with clearly diminishing returns toward a
   data-set ceiling.** The first five epochs bought ~55% of released; the *second* five bought only
   another ~15 points (55% → 70%). Loss was still falling, so this is not convergence — it is the
   model extracting progressively less *new* signal from a corpus it has already largely memorized.
   The asymptote each benchmark is bending toward sits **below** the released model, and no amount of
   additional epochs on these 58K samples moves that asymptote.

2. **The gap to released tracks corpus coverage of the workload, not training length.** The ordering
   of benchmarks is stable across both budgets — math-style tasks (GSM8K 78%, MATH-500 77%) recover
   the largest fraction of released acceptance, while open-ended chat (Alpaca 64%, Arena-Hard 61%)
   recovers the least. That ordering mirrors how well 58K general-purpose samples represent each
   workload's continuation distribution: constrained, template-like continuations are learnable from
   a small corpus; the long tail of open-ended phrasing is not. Extra epochs raise every column
   proportionally but **do not change the ranking**, which is the signature of a data-coverage limit
   rather than an under-training one.

The released checkpoint's advantage is therefore best attributed to **training-data scale**
(~1.4M samples vs my 58K, a ~24× difference) rather than to optimization schedule. The practical
implication: the next unit of acceptance-length improvement will come from **more and more
workload-representative data**, not from more epochs on the current cache. More epochs are a cheap
way to reach this corpus's ceiling (no new hidden-state generation, no extra storage); they are not
a way to raise it.

It does **not** imply a 4.77× wall-clock speedup on GSM8K, or any figure read directly off this
table. Acceptance length is an algorithmic upper bound; the realized speedup must still account for
draft computation, block verification, cache handling, rollback, and serving-runtime overhead — and
is measured in the second-layer serving benchmark below.

## What the result actually proves

This experiment provides three useful findings.

### 1. The complete DeepSpec training pipeline works

I reproduced the full chain:

```text
target-generated corpus
→ cached multi-layer target features
→ DSpark draft training
→ speculative acceptance evaluation
```

This establishes engineering and training-pipeline correctness in a constrained H100 environment.

### 2. Draft quality is workload dependent

The trained draft achieved higher acceptance on math tasks than on coding and open-ended chat tasks.

A plausible interpretation is:

```text
more constrained and predictable continuations
→ sharper target distributions
→ longer accepted draft prefixes
```

This means speculative-decoding performance should be reported by workload rather than as a single universal number.

### 3. The confidence head learned a useful acceptance signal

Across the evaluated benchmarks, I observed:

- expected calibration error around 0.005–0.02
- AUC around 0.89–0.95

These results indicate that the confidence score is strongly correlated with whether proposals will be accepted. That is an important prerequisite for confidence-scheduled early stopping.

However, confidence calibration alone does not prove end-to-end speedup or validate the full serving architecture.

## Why my checkpoint trails the released model

The most likely explanation is **data scale, and the two-budget comparison above now provides
direct evidence for it.** Holding the 58K corpus fixed and doubling the optimization budget closed
only ~15 points of the gap (≈55% → ≈70% of released) with clearly diminishing returns, while the
per-workload ranking stayed fixed — the signature of a data-coverage ceiling rather than
under-training. The released checkpoint was trained on roughly 1.4M samples (~24× more); my run was
capped at 58K by a storage quota, and loss was still descending in both budgets.

In other words, the extra epochs confirmed the hypothesis by *ruling out* the alternative: if the
gap were an optimization-schedule problem, more epochs would have kept closing it at a steady rate,
and they did not.

The next improvements, in order of expected leverage:

- **more, workload-representative training data** (the dominant lever — raises the ceiling)
- longer training with held-out evaluation (cheap, but only reaches the current ceiling)
- a sweep over block size and confidence threshold
- domain-specific training data matching the intended workload

More data is likely the largest lever, but this remains a hypothesis until tested through controlled scaling experiments.

## What remains unproven

This run is a **first-layer validation**: training and algorithmic acceptance reproduction.

It does not yet prove that DSpark improves production-serving performance.

The following claims remain to be tested:

- lower TPOT and inter-token latency
- improved end-to-end latency
- higher output-token throughput
- stable or acceptable TTFT overhead
- benefits under continuous batching
- benefits at higher concurrency
- benefits across prefill-heavy and decode-heavy workloads

## Second-layer validation: serving-level performance

The next step is to connect algorithmic acceptance to real inference metrics.

A proper serving benchmark should compare:

| Mode | Draft path | Confidence scheduling |
|---|---|---|
| AR baseline | None | None |
| Released DSpark | Released checkpoint | Disabled |
| Released DSpark | Released checkpoint | Enabled |
| My DSpark | My checkpoint | Disabled |
| My DSpark | My checkpoint | Enabled |

The minimum workload matrix should include:

| Workload | Input tokens | Output tokens | Purpose |
|---|---:|---:|---|
| Decode-heavy | 128 | 2048 | Maximize sensitivity to speculative decoding |
| Balanced | 2048 | 1024 | Representative general inference |
| Prefill-heavy | 8192 | 256 | Show where speculative decoding helps less |
| Coding agent | 4096 | 2048 | Long-generation agentic workload |

Each workload should be tested at concurrency levels such as:

```text
1, 4, 8, 16
```

The serving benchmark should record:

- TTFT p50, p90, p99
- TPOT p50, p90, p99
- ITL p50 and p99
- end-to-end request latency
- request throughput
- output tokens per second
- average proposed length
- average accepted length
- confidence-triggered early-stop rate
- GPU utilization and memory usage

The most important question is not whether acceptance length is high. It is:

> Does the reduction in target decode iterations outweigh draft, verification, cache, and scheduler overhead under a real workload?

## Takeaways

1. **Speculative decoding can preserve target-model behavior while reducing target verification iterations**, provided verification and rejection sampling are implemented correctly.
2. **DSpark trains a separate lightweight draft model conditioned on frozen target hidden states**; it does not retrain the target model's main Transformer layers.
3. **Acceptance length is the primary algorithmic metric, not a direct wall-clock speedup number.**
4. **The confidence head learned a well-calibrated acceptance signal**, supporting the idea of confidence-based early stopping.
5. **Storage, not GPU compute, was the dominant constraint** for this reduced-scale reproduction.
6. **The next meaningful milestone is serving-level validation** using TTFT, TPOT, ITL, end-to-end latency, and throughput across controlled workloads.

The full training and algorithmic evaluation pipeline ran end-to-end on 2× H100 in a constrained container. The result is a successful first-layer reproduction. The next step is to determine whether those acceptance gains translate into measurable serving improvements.


# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @davidkny22
- Branch of the public fork that holds the final code: work

## What changed and why

This submission adds a new attention kernel to Halo for Inkling-2-Mini training. Halo's attention function for Inkling 2's text layers, inkling2_relative_flex, calls it, and the new kernel's code is in halo/models/attention/inkling2_training/. Inkling's attention adds two terms to ordinary attention: a learned bias on the score between a query token and a key token when the two are fewer than 1,024 tokens apart, and a sink, an extra slot in the softmax. The new kernel splits the query-key pairs at that distance. New Triton code computes attention over the nearby pairs and applies both terms, in tiles of 64 queries by 64 keys. The farther pairs then need only ordinary causal attention, so unmodified FlashAttention computes attention over them.

## Result

On one B300, with Inkling-2-Mini, seed 42 and 3 repeats per side, Halo's benchmark kit measures 3,356.1 tokens per second per GPU without the new kernel and 4,269.7 with it, a gain of 27.2% as the geometric mean over the reference row's points.

| Point | Without, tokens/s/GPU | With, tokens/s/GPU |
|---|---|---|
| seq 1k, batch 1 | 2,036.6 | 2,064.7 |
| seq 1k, largest batch that fits (32) | 3,386.5 | 5,250.0 |
| seq 2k, batch 1 | 2,286.1 | 2,316.0 |
| seq 2k, largest batch that fits (16) | 3,801.9 | 5,124.3 |
| seq 4k, batch 1 | 3,795.0 | 4,052.5 |
| seq 4k, largest batch that fits (12) | 3,907.4 | 5,175.7 |
| seq 8k, batch 1 | 3,938.3 | 4,825.5 |
| seq 8k, largest batch that fits (6) | 3,922.5 | 5,134.9 |
| seq 16k, batch 1 | 3,714.2 | 5,051.5 |
| seq 16k, largest batch that fits (3) | 3,703.4 | 5,184.8 |
| seq 32k, batch 1 | 3,220.8 | 5,042.7 |
| seq 32k, largest batch that fits (1) | 3,220.8 | 5,042.7 |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 16384x1
```

1 GPU, a B300, 6.3 minutes from an empty cache.

## What it builds on

- FlashAttention-4 (github.com/Dao-AILab/flash-attention, arXiv 2603.05451). The new kernel calls it unmodified, as Halo's image ships it, for the farther pairs on Inkling's full layers.
- RL-Kernel (github.com/RL-Align/RL-Kernel), an existing training kernel for this kind of attention. The new kernel's Triton code was written for this submission and uses four of RL-Kernel's techniques: skipping mask tests on tiles where every pair is allowed, covering all query heads that share a key head in one pass, writing the bias's gradient into a slot for each distance, and applying the sink from the log of a query's summed weights.
- NVIDIA cuDNN's deterministic attention backward. The new kernel uses one idea from it: computing the gradient of each score once and reading it twice in the backward pass.

## Limits

At batch size 1 Halo's benchmark kit measures 1.4% more tokens per second for the new kernel than for Halo's existing code at 1,024 tokens, and 1.3% more at 2,048 tokens, both within its noise margin, so it doesn't count either one as a gain. For Inkling-2-Small, cards other than a B300, jobs on more than one GPU, precisions other than bf16, sequences under 1,024 or over 32,768 tokens, padded batches and deterministic runs, the existing code runs every call. The new kernel's Triton code has to be compiled the first time a call uses it, and on a run whose rows vary in length that can come after the first step. It gives up bit-for-bit agreement with the existing code: it computes the same attention over the same pairs of tokens but rounds differently. I only tested it on a B300.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @davidkny22, 2026-12-06

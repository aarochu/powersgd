# Experiments index

One row per experiment folder. Every number in a folder's README comes from the files in that folder. Node-hours are
by elapsed time from `sacct`; charged hours may differ. Single-seed results, emulated fp8 and the modeled slow link are
labeled as such in each README.

| Folder | Issue | What | Jobs | Node-hours | Headline |
|---|---|---|---|---|---|
| [`paper_reproduction/`](paper_reproduction/) | - | Table 3: CIFAR-10 ResNet-18 and WikiText-2 LSTM, paper code, NCCL, 16 GPUs, 3 seeds | 24 jobs, see folder | see folder | CIFAR-10: SGD 94.1%, Rank 2 94.4%, Rank 4 94.5%; Rank 2 is 13% slower per batch than SGD on NCCL |
| [`organized/`](organized/) | - | First NanoGPT runs with `train_ddp.py` (seed 1, 1 and 2 nodes, a 6000-step run) | 60622124, 60623329, 60623330, 60626982, 60627319 | see `MANIFEST.md` | PowerSGD sends 59-156x less, 4-13% slower per step |
| [`gloo_scaling/`](gloo_scaling/) | - | Paper code with the Gloo backend, 8 and 16 GPUs, 10 epochs | 60949651, 60951117-60951120 | 0.21 | Rank 2 about half the time per batch of SGD when communication is slow |
| [`scaling_grid/`](scaling_grid/) | #16 | Paper code, NCCL and Gloo, 1-16 GPUs, 10 epochs; Gloo seeds 2-3 at 8 and 16 GPUs | 62320977-62320996, 62320998-62321001 | 0.93 | NCCL: Rank 2 slower per batch at every size (+34% to +4.5%); Gloo: 41-50% faster from 2 GPUs up |
| [`gloo_full/`](gloo_full/) | #17 | Paper code, Gloo, 16 GPUs, 300 epochs, SGD and Rank 2, 3 seeds | 62320971-62320976 | 4.07 | Rank 2 reaches 93% in 0.72x SGD's time under Gloo (1.04x on NCCL), all 3 seeds |
| [`paper_reproduction/lm16_spacy/`](paper_reproduction/lm16_spacy/) | #20 | WikiText-2 LSTM, SGD, original spaCy tokenizer, 16 GPUs, 90 epochs | 62321105 | 0.26 | Test perplexity 93.9 (whitespace 99.6, paper 91), 1 seed |
| [`smoke_tests/`](smoke_tests/) | #11 | GPU smoke tests of the new code | 62006046 | 0.49 | Found and fixed two bugs; all checks pass |
| [`nanogpt_seeds/`](nanogpt_seeds/) | #12 | NanoGPT seeds 2-3 (seed 1 from `organized/`), 1 and 2 nodes | 62006912, 62006917 | 1.31 | Ordering holds over 3 seeds: DDP 1.481 [1.475, 1.488], rank 4 1.509, rank 2 1.765, rank 1 2.307 (1 node) |
| [`nanogpt_precision/`](nanogpt_precision/) | #13 | fp16, bf16, emulated fp8 gradients; PowerSGD rank 4 on fp16 | 62006918 | 0.37 | fp16/bf16 halve the payload at no loss; rank 4 on fp16 sends 117x less than DDP fp32 |
| [`nanogpt_slowlink/`](nanogpt_slowlink/) | #14 | Modeled 10 Gbit/s link | 62006920 | 0.36 | PowerSGD steps 32-34% faster than DDP, but DDP still reaches its best loss sooner (101 s vs 185 s for rank 4) |
| [`nanogpt_large/`](nanogpt_large/) | #15 | 25M and 85M-parameter NanoGPT; the 85M model on 4, 8 and 16 GPUs with a profiled step | 62006924, 62006927, 62010554, 62010559, 62010560 | 4.18 | Compression overhead shrinks with model size (rank 4: +12%, +7.3%, +3.7%); at 16 GPUs the all-reduce is 2.5% of GPU time, so PowerSGD stays 2-4% slower |
| [`resnet18_ddp/`](resnet18_ddp/) | #18 | ResNet-18, 30 epochs, `train_ddp.py` | 62006947 | 0.14 | DDP 92.54%, rank 4 91.88%, rank 2 91.09%, rank 1 87.33%; 15-46% slower per step |
| [`nanogpt_tp/`](nanogpt_tp/) | #19 | Tensor vs data parallelism (`train_tensor.py`) | 62006949, 62006950 | 0.81 | Tensor parallelism moves 28-56x more data; PowerSGD shrinks only the gradient part |

Not run: real fp8 (A100 has none), the spaCy LSTM for methods other than SGD, a real slow network.

## Compute used

Elapsed node-hours are from `sacct` (elapsed x nodes) in each folder. Charged hours come from NERSC Iris, which charges
per node with its own factors; they were read per user, not per batch.

| Batch | Jobs | Elapsed |
|---|---|---|
| Table 3 reproduction (`paper_reproduction/`) | 24 | 36.9 GPU-hours (about 9.2 node-hours) |
| First NanoGPT round (`organized/`) | 5 | 7.2 GPU-hours (about 1.8 node-hours) |
| Gloo, 10 epochs (`gloo_scaling/`) | 5 | 0.21 node-hours |
| Nov 25-26 batch (smoke tests, #12-#15, #18, #19) | 13 | about 7.7 node-hours |
| Nov 30 batch: #16 (0.93), #17 (4.07), #20 (0.26) | 31 | 5.27 node-hours |

Charged, from Iris (per-user GPU allocations, last updated 2026-12-01, after the Nov 30 batch):

| User | Charged GPU node-hours | Before the Nov 30 batch | User allocation | Left |
|---|---|---|---|---|
| Aaron | 27 | 22 | 50 | 23 |
| Nayan | 26 | 26 | 100 | 74 |

Iris lists a charge factor of 1 for both and shows whole node-hours. The Nov 30 batch (all submitted by Aaron) raised
Aaron's charge by 5, in line with its 5.27 elapsed node-hours; Nayan's is unchanged. Charged hours were read per user,
so the earlier batches cannot be split out of these totals. The project had 1,661 GPU node-hours left on 2026-11-30,
before the Nov 30 batch; the project total after it was not read.

# PowerSGD paper reproduction: Table 3 on Perlmutter

16 GPUs (4 nodes x 4 A100, NCCL), paper hyperparameters, 3 seeds each, mean [min, max].
Generated with `./perlmutter/submit_paper.sh table3` and `paper-code/analyze_results.py`
(raw output in `summary.md`). Every individual run (seed, unrounded result, timings) is listed in
`per_run.md`. The raw per-run files (config, metric log, timers, Slurm log) are in
`powersgd_raw_runs.tgz`; to recompute the tables:

    mkdir -p raw && tar xzf powersgd_raw_runs.tgz -C raw && python ../../paper-code/analyze_results.py raw

All runs used 36.9 GPU-hours in total: elapsed time x allocated GPUs for the 24 jobs (16 A100s each),
from `sacct` `ElapsedRaw` and `AllocTRES`. These are not charged hours, which NERSC computes per node with
its own charge factors. Gradient size per step (bits logged / steps): 44.7 MB for ResNet-18 (11.17M
parameters) and 115.9 MB for the LSTM (28.98M parameters). Slurm's average GPU
utilization was 43-48% for ResNet18 and 95-96% for the LSTM, with 2.5-4.2 GB of GPU memory in use
(per-job values in `gpu_usage.txt`).

## Image classification: ResNet18 on CIFAR-10 (300 epochs)

| Algorithm | Test accuracy (ours) | Paper | MB/epoch (ours) | Paper | ms/batch (ours) | vs SGD | Paper vs SGD |
|---|---|---|---|---|---|---|---|
| SGD | 94.1% [94.1, 94.1] | 94.3% | 1073 | 1023 | 26.2 | +0% | +0% |
| Rank 1 | 93.3% [93.1, 93.4] | 93.6% | 4 | 4 | 28.3 | +8% | -26% |
| Rank 2 | 94.4% [94.3, 94.4] | 94.4% | 8 | 8 | 29.6 | +13% | -23% |
| Rank 4 | 94.5% [94.3, 94.7] | 94.5% | 15 | 14 | 33.2 | +27% | -16% |

![CIFAR-10 curves](curves_cifar16_cifar.png)

### Time to accuracy (NCCL reference for the Gloo runs)

First epoch at which test accuracy (`last_accuracy`, `split` test, in each run's `metrics.jsonl`) reaches 93% and
94%, and the wall-clock time to it, measured from the run's first record (the clock `analyze_results.py` uses;
evaluation included). Seeds 1, 2, 3.

| Algorithm | 93%: epoch | 93%: seconds | vs SGD | 94%: epoch | 94%: seconds | vs SGD |
|---|---|---|---|---|---|---|
| SGD | 152, 152, 153 | 214 [205, 226] | 1.00x | 192, 216, 195 | 280 [267, 292] | 1.00x |
| Rank 1 | 181, 256, 184 | 295 [258, 361] | 1.38x | never (final 93.06-93.40%) | - | - |
| Rank 2 | 154, 154, 153 | 222 [220, 227] | 1.04x | 168, 183, 167 | 250 [240, 261] | 0.89x |
| Rank 4 | 153, 151, 153 | 240 [235, 251] | 1.12x | 168, 155, 166 | 257 [241, 275] | 0.92x |

SGD, Rank 2 and Rank 4 reach 93% right after the learning-rate drop at epoch 150 (`optimizer_decay_at_epochs`
[150, 250]), so time to 93% is mostly 150 epochs times the time per epoch. 94% is just below SGD's final accuracy
(94.075-94.083%), so SGD crosses it late; Rank 2 reaches 94% first even though it is 13% slower per batch. That
difference comes from accuracy, not communication, so 93% is the threshold to compare against the Gloo runs.

## Language modeling: 3-layer LSTM on WikiText-2 (90 epochs)

| Algorithm | Test perplexity (ours) | Paper | MB/epoch (ours) | Paper | ms/batch (ours) | vs SGD | Paper vs SGD |
|---|---|---|---|---|---|---|---|
| SGD | 99.6 [99.4, 99.9] | 91 | 7882 | 7730 | 28.8 | +0% | +0% |
| Rank 1 | 111.2 [110.5, 112.0] | 102 | 25 | 25 | 26.5 | -8% | -56% |
| Rank 2 | 101.4 [100.9, 102.1] | 93 | 39 | 38 | 27.1 | -6% | -53% |
| Rank 4 | 98.9 [98.3, 99.3] | 91 | 65 | 64 | 28.1 | -3% | -55% |

![WikiText-2 curves](curves_lm16_lm.png)

### LSTM with the original spaCy tokenizer (issue #20)

One SGD run with `LM_TOKENIZER=spacy`, otherwise identical to the Table 3 LSTM runs (16 GPUs, NCCL, 90 epochs,
seed 1): job 62321105, 2026-11-30, 4 nodes, 00:03:56 elapsed (0.26 node-hours by elapsed time; charged hours may
differ), COMPLETED with exit code 0. Every rank's log prints `LM tokenizer: spacy` and
`LM vocabulary: 28869 tokens, 2127402 training tokens`, the original vocabulary size. Files:
[`lm16_spacy/`](lm16_spacy/).

| Tokenizer | Seeds | Test perplexity (`last_perplexity`, epoch 90) | Paper | ms/batch | Batches (90 epochs) | MB/epoch |
|---|---|---|---|---|---|---|
| whitespace (Table 3 above) | 3 | 99.6 [99.4, 99.9] | 91 | 28.8 | 6,119 | 7882 |
| spaCy | **1** | **93.9** (93.85) | 91 | 28.6 | 6,299 | 8106 |

- spaCy closes about two thirds of the gap: SGD is 2.9 points above the paper instead of 8.6. The remaining 2.9 points
  are not explained; from one seed we cannot tell how much of it is seed noise (the three whitespace seeds span 0.5).
- Perplexities from different tokenizations are not strictly comparable, because the vocabulary and token stream
  differ. The spaCy run is the one comparable with the paper, which used spaCy.
- spaCy produces 1.9% more training tokens (2,077 vs 2,039 rows of 1,024 tokens across the 16 GPUs). With the last
  partial chunk of 30 rows rounded up, an epoch has 70 batches instead of 68 (6,299 vs 6,119 over 90 epochs, from
  `timer_summary.json`), so 2.9% more data per epoch. Time per batch is the same (28.6 vs 28.8 ms).
- Only SGD was rerun. The other methods were not rerun with spaCy, so whether their offsets shrink by the same amount
  is not tested.
- The log ends with `TCPStore` "recvValue failed" warnings from ranks on other nodes at 18:21:07, after epoch 90 was
  logged and `DONE` was written: rank 0 shut its store down first. It is a shutdown message, not a failure; the job
  exited with code 0.

## Findings

1. **Accuracy reproduces.** On CIFAR-10, Rank 2 and Rank 4 match the paper exactly and equal or beat
   SGD; Rank 1 is 0.3 points below the paper. On WikiText-2, quality improves with rank and Rank 4
   matches SGD, as in the paper.
2. **Compression reproduces.** Data sent per epoch matches the paper for every method
   (243x for Rank 1 and 136x for Rank 2 on ResNet18; 310x for Rank 1 on the LSTM).
3. **LSTM perplexities are about 8-9 points higher than the paper for every method, SGD included.**
   Because the offset is the same for all methods, it most likely comes from the data pipeline rather
   than from PowerSGD. The original code tokenized with spaCy (removed here together with the legacy
   torchtext API), which gives a slightly different vocabulary (28,869 vs our 28,913 tokens) and
   token stream. **Tested afterwards (issue #20, 1 seed): with spaCy tokenization, SGD reaches 93.9,
   so the tokenizer cuts SGD's gap to the paper from 8.6 to 2.9 points (about two thirds).** See
   "LSTM with the original spaCy tokenizer" above.
4. **The wall-clock speedups do not reproduce.** The paper ran on 16 Titan X GPUs connected by a
   10 Gbit/s network, where communication dominated. On Perlmutter (NVLink within a node, Slingshot
   between nodes) the full SGD gradient all-reduce takes only 6.4 ms of a 26 ms CIFAR step and 4.4 ms
   of a 29 ms LSTM step. PowerSGD's compression work (per-layer matrix multiplications and
   orthogonalization) costs more than the communication it saves on ResNet18 (+8% to +27% per batch)
   and saves only 3-8% on the larger LSTM, compared with 16-26% and 53-56% in the paper.
   Communication volume, not wall-clock speed, is the part of the result that transfers to a modern
   cluster; the `scaling` experiment (Gloo backend, 1-16 GPUs) tests the bandwidth-limited regime.
5. **A full run is fast:** 300 CIFAR-10 epochs take about 7-8 minutes and 90 LSTM epochs about
   3 minutes on 16 A100s.
6. **How test accuracy is averaged:** the original `CifarTask.test` averages per-batch accuracies with
   equal weight (each GPU tests 625 images in batches of 250, 250 and 125), so reported accuracies move
   in steps of 1/12,000 rather than 1/10,000. CIFAR-10 SGD seeds end at 94.075, 94.075 and 94.083;
   seeds 1 and 2 are different runs (epoch-1 train accuracy 12.3% vs 14.7%) that land on the same step.

Note: the "running-average model" perplexity in `summary.md` is not meaningful for the LSTM. The
original `LanguageModelingTask.test` evaluates `self._model` (in training mode, with dropout) instead
of the averaged copy.

# Gloo, 300 epochs: time to accuracy (issue #17)

PowerSGD paper code (`paper-code/run_experiment.py`) on Perlmutter with `--backend gloo`, 16 GPUs (4 nodes x 4 A100),
CIFAR-10 ResNet-18, the full 300-epoch Table 3 schedule, SGD and Rank 2, seeds 1, 2 and 3. Everything except the
backend is the same as the Table 3 CIFAR-10 runs (`results/paper_reproduction/`), so those runs are the NCCL reference.
The jobs ran on 2026-11-30, submitted with:

```bash
GROUP=gloo16_full BACKENDS=gloo WORKERS=16 SEEDS="1 2 3" EPOCHS=300 TIME=00:20:00 ./perlmutter/submit_scaling.sh
```

Gloo runs over Perlmutter's high-speed network interface (`GLOO_SOCKET_IFNAME=hsn0`).
**This is a slower software backend on a fast network. It does not emulate the paper's 10 Gbit/s Ethernet.**

## Jobs

| Job | Run | Nodes (GPUs) | Elapsed | State |
|---|---|---|---|---|
| 62320971 | SGD, seed 1 | 4 (16) | 00:11:03 | COMPLETED |
| 62320972 | SGD, seed 2 | 4 (16) | 00:10:58 | COMPLETED |
| 62320973 | SGD, seed 3 | 4 (16) | 00:13:53 | COMPLETED |
| 62320974 | Rank 2, seed 1 | 4 (16) | 00:09:53 | COMPLETED |
| 62320975 | Rank 2, seed 2 | 4 (16) | 00:07:37 | COMPLETED |
| 62320976 | Rank 2, seed 3 | 4 (16) | 00:07:42 | COMPLETED |

All exited with code 0 and wrote `DONE`. Together they used 4.07 node-hours by elapsed time (elapsed x 4 nodes, from
`jobs.txt`); the estimate before submitting was about 3.6. Charged hours may differ.

## Time to accuracy

First epoch at which test accuracy (`last_accuracy`, `split` test, in each run's `metrics.jsonl`) reaches 93% and 94%,
and the wall-clock time to it, measured from the run's first record (the clock `paper-code/analyze_results.py` uses;
evaluation included). Seeds 1, 2, 3; mean [min, max]. The NCCL rows are from
`results/paper_reproduction/table3_results.md` and were recomputed with the same code from the Table 3 raw runs
(`powersgd_raw_runs.tgz`); they match.

| Backend | Algorithm | 93%: epoch | 93%: seconds | vs SGD | 94%: epoch | 94%: seconds | vs SGD |
|---|---|---|---|---|---|---|---|
| Gloo | SGD | 152, 151, 152 | 329 [313, 352] | 1.00x | 167, 176, 174 | 372 [354, 398] | 1.00x |
| Gloo | Rank 2 | 154, 154, 153 | 236 [214, 278] | **0.72x** | 190, 222, 173 | 297 [248, 329] | 0.80x |
| NCCL | SGD | 152, 152, 153 | 214 [205, 226] | 1.00x | 192, 216, 195 | 280 [267, 292] | 1.00x |
| NCCL | Rank 2 | 154, 154, 153 | 222 [220, 227] | 1.04x | 168, 183, 167 | 250 [240, 261] | 0.89x |

Per seed, Gloo Rank 2 / Gloo SGD at 93%: 0.86 (seed 1), 0.68 (seed 2), 0.62 (seed 3). At 94%: 0.93, 0.86, 0.62.
All three Rank 2 runs reach 93% before any SGD run (slowest Rank 2 278 s, fastest SGD 313 s).

- **Under Gloo, Rank 2 reaches 93% in 0.72x SGD's time (28% sooner), in all 3 seeds.** On NCCL it takes 1.04x. Both
  methods reach 93% at almost the same epoch (151-154) on both backends, right after the learning-rate drop at epoch 150,
  so the difference is time per epoch, not accuracy per epoch.
- Gloo costs SGD 1.54x its NCCL time to 93% (329 vs 214 s) and Rank 2 only 1.06x (236 vs 222 s).
- 94% is close to the final accuracy, so the epoch at which a run crosses it varies (167-222). On NCCL, SGD ends at
  94.08% and Rank 2 already reaches 94% first (0.89x), so the 94% column mixes accuracy and speed. Use 93% for the
  speed comparison, as for Table 3.
- Rank 2 seed 1 stalled once in its first epoch: epoch 1 was recorded 36.3 s after the run's first record, against
  1.1-1.2 s for seeds 2 and 3. That one-off delay is most of why its 93% time (278 s) is above the other two seeds'
  (214 and 218 s). Its time per batch (38.62 ms) is in line with the other seeds.

![Test accuracy against epoch and training time](curves_gloo16_full_cifar.png)

## Time per batch and data sent

From each run's `timer_summary.json`; mean of 3 seeds (per seed in `per_run.md`).

| Backend | Algorithm | Batch | Communication (`batch.reduce`) | Share of batch | Forward + backward | MB/epoch |
|---|---|---|---|---|---|---|
| Gloo | SGD | 66.5 ms | 46.4 ms | 70% | 14.2 ms | 1073 |
| Gloo | Rank 2 | 38.2 ms (**-42%**) | 17.6 ms | 46% | 14.0 ms | 8 |
| NCCL (Table 3) | SGD | 26.2 ms | - | - | - | 1073 |
| NCCL (Table 3) | Rank 2 | 29.6 ms (+13%) | - | - | - | 8 |

- Compute (forward + backward) is the same for both methods on both backends, about 14 ms. The whole difference is in
  communication. For Rank 2, `batch.reduce` includes the compression work as well as the smaller all-reduce.
- Rank 2 is 42% faster per batch but only 28% faster to 93%, because the run time also includes evaluation (about
  0.4 s per epoch for the two test passes, 0.37-0.45 s across the six runs) and startup.
- Data sent: SGD 2,574.5 billion bits per run, Rank 2 18.95 billion (`bits` in `metrics.jsonl`), a ratio of 135.8x, the
  same as in Table 3 and the 10-epoch Gloo runs. MB = 10^6 bytes; these are the logical bytes handed to all-reduce per
  GPU, not wire traffic.

## Final accuracy (test, epoch 300)

| Backend | Algorithm | `last_accuracy` | Running-average model |
|---|---|---|---|
| Gloo | SGD | 94.3% [94.3, 94.3] | 94.3% [94.2, 94.4] |
| Gloo | Rank 2 | 94.2% [94.0, 94.3] | 94.2% [93.9, 94.4] |
| NCCL (Table 3) | SGD | 94.1% [94.1, 94.1] | - |
| NCCL (Table 3) | Rank 2 | 94.4% [94.3, 94.4] | - |

Unrounded per seed: Gloo SGD 94.29, 94.33, 94.28; Gloo Rank 2 94.17, 93.98, 94.34. On both backends the means are
within 0.3 points of the paper's 94.3% (SGD) and 94.4% (Rank 2). The backend changes the order of floating-point sums, so
runs with the same seed are not identical across backends.

## GPU usage

`gpu_usage.txt` is the Slurm accounting (`TRESUsageInAve`) for these jobs: average GPU utilization 24-25% for SGD and
34-35% for Rank 2, about 2.4 GB of GPU memory. Each run folder also has a 1 Hz `nvidia-smi` CSV per node
(`gpu_<job>_<node>.csv`). Low utilization is expected: under Gloo, 46-70% of each batch is spent communicating.

## Notes

- The `.out` logs (in `slurm_logs.tgz`) contain many repeats of a PyTorch `UserWarning` from
  `paper-code/gradient_reducers.py` ("An output with one or more elements was resized ..."). It is a deprecation warning,
  not an error. This is why the logs are large (about 4 MB each) and are committed compressed.
- The nodes were different for every job, as for Table 3. Step times are compared across jobs here; all are A100 nodes
  of the same queue, and the spread between seeds (37.9-38.6 ms Rank 2, 66.0-67.1 ms SGD) is small.
- Identifiers were redacted by `perlmutter/bundle_results.sh` (the scratch path reads `$SCRATCH`). Nothing else was
  changed.

## Files

| Path | Contents |
|---|---|
| `gloo16_full/<run>/` | `config.json`, `metrics.jsonl`, `timer_summary.json`, `DONE` and the `nvidia-smi` CSVs for each run |
| `summary.md`, `per_run.md` | output of `python paper-code/analyze_results.py results/gloo_full --plots` |
| `curves_gloo16_full_cifar.png` | test accuracy against epoch and against training time (same command) |
| `jobs.txt` | `sacct` job summary |
| `gpu_usage.txt` | `sacct` GPU accounting |
| `slurm_logs.tgz` | the `.out` log of each job |

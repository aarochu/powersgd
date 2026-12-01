# Scaling grid: NCCL and Gloo, 1 to 16 GPUs (issue #16)

PowerSGD paper code (`paper-code/run_experiment.py`), CIFAR-10 ResNet-18, 10 epochs of the 300-epoch schedule, SGD
against Rank 2, on 1, 2, 4, 8 and 16 GPUs (1, 1, 1, 2 and 4 nodes) with both the NCCL and the Gloo backend. This adds
what the earlier Gloo runs (`results/gloo_scaling/`) lacked: a matched NCCL baseline at 8 and 16 GPUs, the rest of the
curve (1, 2, 4 GPUs) and seeds 2 and 3 for Gloo at 8 and 16 GPUs. The jobs ran on 2026-11-30, submitted with:

```bash
BACKENDS=nccl WORKERS="8 16" ./perlmutter/submit_scaling.sh                  # matched NCCL baseline, seed 1
BACKENDS="nccl gloo" WORKERS="1 2 4" ./perlmutter/submit_scaling.sh          # rest of the curve, seed 1
BACKENDS=gloo WORKERS="8 16" SEEDS="2 3" ./perlmutter/submit_scaling.sh      # more Gloo seeds
```

The four seed-1 Gloo runs at 8 and 16 GPUs are the ones from `results/gloo_scaling/` (jobs 60951117-60951120, run
2026-11-06), copied into `scaling/` so the grid is in one folder; their job records stay in
`results/gloo_scaling/gloo_jobs.txt`. Gloo runs over Perlmutter's high-speed network interface (`GLOO_SOCKET_IFNAME=hsn0`).
**Gloo here is a slower software backend on a fast network. It does not emulate the paper's 10 Gbit/s Ethernet.**

## Jobs

24 new jobs, 62320977-62320996 and 62320998-62321001, all COMPLETED with exit code 0, 45 s to 2 min 44 s each
(`jobs.txt`). Together they used 0.93 node-hours by elapsed time (elapsed x nodes). Charged hours may differ.
Seeds: 1 everywhere, plus 2 and 3 for Gloo at 8 and 16 GPUs.

## Time per batch

From each run's `timer_summary.json` (`batch` and `batch.reduce`). Gloo at 8 and 16 GPUs: mean of 3 seeds, range in
brackets; everything else is 1 seed. "Comm." is `batch.reduce` as a share of the batch; for Rank 2 it includes the
compression work.

| GPUs | NCCL SGD | NCCL Rank 2 | Rank 2 vs SGD | Gloo SGD | Gloo Rank 2 | Rank 2 vs SGD |
|---|---|---|---|---|---|---|
| 1 | 18.9 ms (comm. 3%) | 25.3 ms (22%) | +34% | 19.7 ms (3%) | 25.2 ms (21%) | +28% |
| 2 | 21.8 ms (11%) | 26.1 ms (22%) | +20% | 45.8 ms (57%) | 27.1 ms (26%) | **-41%** |
| 4 | 22.1 ms (11%) | 26.4 ms (24%) | +19% | 53.4 ms (63%) | 28.9 ms (30%) | **-46%** |
| 8 | 23.2 ms (19%) | 26.9 ms (25%) | +16% | 64.3 ms [63.5, 65.0] (69%) | 31.9 ms [31.3, 32.3] (36%) | **-50%** |
| 16 | 28.6 ms (31%) | 29.8 ms (31%) | +4.5% | 71.7 ms [71.5, 72.1] (72%) | 37.6 ms [36.7, 38.4] (46%) | **-48%** |

Per seed, Gloo Rank 2 vs SGD: -49.9%, -49.6%, -51.9% at 8 GPUs and -46.8%, -47.3%, -48.8% at 16 GPUs.

![Time per batch and communication share by GPU count and backend](scaling_grid.png)

- **With NCCL, Rank 2 is slower per batch at every size** (+34% on 1 GPU down to +4.5% on 16). On 1 GPU nothing is
  communicated, so the +34% (+28% under Gloo) is the cost of the compression itself; the gap narrows as SGD's
  all-reduce grows with the GPU count. At 16 GPUs this 10-epoch, 1-seed run gives +4.5%, while Table 3 (300 epochs,
  3 seeds, also NCCL on 16 GPUs) gives +13% (26.2 vs 29.6 ms); use Table 3's figure for NCCL at 16 GPUs.
- **With Gloo, Rank 2 is 41-50% faster per batch from 2 GPUs up**, in all 3 seeds at 8 and 16 GPUs. Gloo is slow even
  inside one node (2 and 4 GPUs share a node): SGD's batch goes from 19.7 ms on 1 GPU to 45.8 ms on 2.
- Gloo makes SGD 2.1-2.8x slower per batch than NCCL from 2 GPUs up, and Rank 2 only 1.04-1.26x. Compression protects
  Rank 2 from the slower backend.
- Compute does not change: forward + backward is about 13-14 ms in every run (`per_run.md`).
- Whether a faster batch means faster training is answered by the 300-epoch runs in `results/gloo_full/`: under Gloo,
  Rank 2 reaches 93% in 0.72x SGD's time.

### Speedup over 1 GPU

`summary.md` (from `paper-code/analyze_results.py`) gives the Figure 3 / Table 5 style speedup, W x (1-GPU SGD
ms/batch) / (W-GPU ms/batch) with the per-GPU batch fixed, i.e. epoch time against 1-GPU SGD on the same backend:

| GPUs | NCCL SGD | NCCL Rank 2 | Gloo SGD | Gloo Rank 2 |
|---|---|---|---|---|
| 2 | 1.73x | 1.45x | 0.86x | 1.46x |
| 4 | 3.41x | 2.86x | 1.48x | 2.73x |
| 8 | 6.51x | 5.62x | 2.45x | 4.95x |
| 16 | 10.58x | 10.12x | 4.40x | 8.40x |

## Accuracy

These are 10-epoch runs of a 300-epoch schedule, so their accuracy (in `per_run.md`, 38.7-81.1%) only shows that each
run trained; it is not a comparison of methods. Larger GPU counts run fewer steps in 10 epochs (3,899 batches on 1 GPU,
239 on 16), so they are further from converged.

## Data sent

`bits` per run (`metrics.jsonl`): at 16 GPUs, SGD 85.8 billion and Rank 2 0.63 billion, a ratio of 135.8x, the same as in
Table 3 and `results/gloo_full/`. The totals double each time the GPU count halves, because the run takes twice as many
steps. On 1 GPU nothing is sent (`bits` 0 for SGD; Rank 2 still logs its compressed payload, 10.3 billion bits, though no
all-reduce crosses GPUs). MB = 10^6 bytes; logical bytes handed to all-reduce, not wire traffic.

## Notes and caveats

- **1 seed** except Gloo at 8 and 16 GPUs (3 seeds). The seed-to-seed spread there is at most 1.7 ms per batch.
- **The first batch includes one-time setup** (up to 0.73 s for Gloo SGD, against about 0.07 s per later batch), and a
  10-epoch run at 16 GPUs has only 239 batches, so it raises the mean. Without the first batch, Gloo SGD at 16 GPUs is
  69.0 ms instead of 71.7 and Rank 2 37.5 instead of 37.6, so the change vs SGD is -46% instead of -48%; at 8 GPUs and
  on NCCL the shift is at most 1.4 ms. No conclusion above changes. The tables use the `timer_summary.json` means, as
  everywhere else in the repo.
- Jobs ran on different nodes. All are A100 nodes from the same queue; within a size, the seeds agree closely.
- `gpu_usage.txt` (Slurm `TRESUsageInAve`) is unreliable for one- or two-minute jobs; each new run folder has 1 Hz
  `nvidia-smi` CSVs (`gpu_<job>_<node>.csv`) instead. The seed-1 Gloo runs copied from `results/gloo_scaling/` have
  none.
- The logs contain the same harmless PyTorch `UserWarning` as the other paper-code runs. Identifiers were redacted by
  `perlmutter/bundle_results.sh`.

## Files

| Path | Contents |
|---|---|
| `scaling/<run>/` | `config.json`, `metrics.jsonl`, `timer_summary.json`, `DONE` (and `nvidia-smi` CSVs for the new jobs) for all 28 runs |
| `summary.md`, `per_run.md` | output of `python paper-code/analyze_results.py results/scaling_grid` |
| `scaling_grid.png` | `python tools/plot_experiments.py scaling results/scaling_grid/scaling/* --out results/scaling_grid/scaling_grid.png` (each seed is a point) |
| `jobs.txt` | `sacct` job summary for the 24 new jobs |
| `gpu_usage.txt` | `sacct` GPU accounting for the 24 new jobs |
| `slurm_logs.tgz` | the `.out` log of all 28 runs |

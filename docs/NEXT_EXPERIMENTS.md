# Next experiments: what they answer and how to run them

Code for the deck's next steps and the gaps in the current results. Costs in the plan below are the estimates made
before running, from earlier jobs or time-limit caps. Anything that could exceed 2 node-hours is marked: agree on it
before submitting.

## Status (2026-11-30)

| # | Status | Results | Used (node-hours, elapsed) |
|---|---|---|---|
| 1 | done, 1 and 2 nodes | [`results/nanogpt_seeds/`](../results/nanogpt_seeds) | 1.31 |
| 2 | done | [`results/nanogpt_precision/`](../results/nanogpt_precision) | 0.37 |
| 3 | done (10 Gbit/s only) | [`results/nanogpt_slowlink/`](../results/nanogpt_slowlink) | 0.36 |
| 4 | done: medium and large on 1 node, large on 2 and 4 nodes, step 100 profiled at 16 GPUs | [`results/nanogpt_large/`](../results/nanogpt_large) | 4.18 |
| 5 | done (issue #16) | [`results/scaling_grid/`](../results/scaling_grid) | 0.93 for 5-7 |
| 6 | done (issue #16) | [`results/scaling_grid/`](../results/scaling_grid) | (in 5) |
| 7 | done (issue #16) | [`results/scaling_grid/`](../results/scaling_grid) | (in 5) |
| 8 | done, 3 seeds (issue #17; agreed) | [`results/gloo_full/`](../results/gloo_full) | 4.07 |
| 9 | done (write-up, with the measured numbers from 11) | [`tensor_parallelism.md`](tensor_parallelism.md) | - |
| 10 | done (30 epochs, 1 node) | [`results/resnet18_ddp/`](../results/resnet18_ddp) | 0.14 |
| 11 | done (tp 2 on 1 node, tp 4 with 12 heads on 2 nodes) | [`results/nanogpt_tp/`](../results/nanogpt_tp) | 0.81 |
| LSTM tokenizer | done, SGD, 1 seed (issue #20) | [`results/paper_reproduction/table3_results.md`](../results/paper_reproduction/table3_results.md) | 0.26 |

The smoke tests ran first (job 62006046, 0.49 node-hours) and found two bugs, both fixed before the batch jobs:
[`results/smoke_tests/`](../results/smoke_tests). Every job and its cost is in
[`results/EXPERIMENTS.md`](../results/EXPERIMENTS.md). What is left, and who owns it, is in
[`FINAL_CHECKLIST.md`](FINAL_CHECKLIST.md).

## Plan

| # | Question | How | Nodes | Cap (time limit) | Expected use |
|---|---|---|---|---|---|
| 1 | Are the NanoGPT gaps bigger than seed noise? | `scripts/nanogpt_seeds.sbatch` | 1 (or 2) | 0.75 node-h (1.5) | about 0.4-0.5 (0.8-1.0) |
| 2 | Lower-precision gradients (fp16, bf16, fp8) | `scripts/nanogpt_precision.sbatch` | 1 | 0.67 node-h | about 0.35-0.45 |
| 3 | PowerSGD on a modeled 10 Gbit/s link | `scripts/nanogpt_slowlink.sbatch` | 1 | 0.75 node-h | about 0.35 |
| 4 | Larger models (25M and 85M parameters), up to 16 GPUs with one profiled step | `scripts/nanogpt_large.sbatch` | 1, 2 or 4 | 1-4 node-h per job | not measured; timing check first |
| 5 | Matched NCCL baseline for the Gloo runs | `perlmutter/submit_scaling.sh` | 2-4 | 2.0 node-h | small (Gloo versions took 50-73 s) |
| 6 | Rest of the scaling curve (1, 2, 4 GPUs) | `perlmutter/submit_scaling.sh` | 1 | 2.0 node-h | small |
| 7 | More seeds for the Gloo runs | `perlmutter/submit_scaling.sh` | 2-4 | 4.0 node-h | about 0.4 |
| 8 | Time to accuracy under Gloo (full 300 epochs) | `perlmutter/submit_scaling.sh` | 4 | 12 node-h | **about 3.6, over 2: agree first** |
| 9 | Data vs tensor parallelism | [`docs/tensor_parallelism.md`](tensor_parallelism.md) | - | - | write-up, no compute |
| 10 | ResNet-18 trained with our own DDP trainer | `scripts/time_epoch_1node.sh`, then `scripts/tier1_resnet18_1node.sbatch` | 1 | 0.33 (timing) + 1.0 (placeholder) | not measured; timing first |
| 11 | Tensor vs data parallelism, measured | `scripts/smoke_tp.sh`, then `scripts/nanogpt_tp.sbatch` | 1 (or 2) | 0.33 (smoke) + 0.75 (1.5) | not measured; roughly 0.3-0.5 |

Experiments 1-4 and 10 use `train_ddp.py` (NanoGPT, and ResNet-18 for 10); 11 uses `train_tensor.py`. 5-8 use the paper code
(`paper-code/run_experiment.py`, CIFAR-10 ResNet-18), the same code as Table 3 and `results/gloo_scaling/`.

## 0. Before anything

On a Perlmutter login node:

```bash
cd $SCRATCH/powersgd && git pull
export SBATCH_ACCOUNT=<your project>     # read by sbatch for the scripts/*.sbatch jobs (they have no -A line)
export NERSC_ACCOUNT=<your project>      # read by perlmutter/submit_scaling.sh
```

Data is already in `$SCRATCH/powersgd/data` if `python tools/prepare_data.py` and `bash perlmutter/setup.sh` were run
once. Submit everything from `$SCRATCH/powersgd` (the scripts write `logs/` relative to it).

**Run the smoke test first** after any change to the trainer. It passed on Perlmutter for the code that produced the
results (`results/smoke_tests/`):

```bash
salloc -N 1 -C gpu -G 4 -q interactive -t 00:20:00 -A $SBATCH_ACCOUNT
bash scripts/smoke_next.sh
```

It runs 12 short configurations on synthetic data and prints a table. Check that every row says `ok`, that
`smoke_large_*` fit in memory, and that the last line, the measured extra step time for the modeled 10 Gbit/s link,
says `PASS` (at least about 90% of the expected delay). `smoke_r4_fp16` (PowerSGD on fp16 buckets) is allowed to fail; if it does, drop
`powersgd:4:fp16` from experiment 2.

## 1. NanoGPT seeds

```bash
sbatch scripts/nanogpt_seeds.sbatch                 # seeds 2 and 3: DDP, PowerSGD rank 1, 2, 4, 2000 steps
```

```bash
sbatch -N 2 scripts/nanogpt_seeds.sbatch            # the same on 2 nodes (8 GPUs)
```

Runs are named `gpt_<mode>_s<seed>_<nodes>node_<jobid>`. With seed 1 from `results/`, this gives 3 seeds per
configuration. 1-node jobs have run on 80 GB A100s and 2-node jobs on 40 GB A100s, matching the earlier runs of each
setup; check the `device` in each run's `metrics.jsonl` start line before pooling seeds.

## 2. Gradient precision

```bash
sbatch scripts/nanogpt_precision.sbatch             # DDP fp32/fp16/bf16/fp8_e4m3/fp8_e5m2, PowerSGD r4 fp32/fp16
```

fp16 and bf16 really halve the payload. **fp8 is emulated**: the gradient is quantized to fp8 and back, then sent as
fp32 (A100 has no fp8). The loss curve is a real test of fp8 numerics, but the logged bytes and step time are fp32's;
report fp8's payload as computed (one quarter of fp32), not measured.

## 3. Modeled slow link

```bash
sbatch scripts/nanogpt_slowlink.sbatch              # each method with no delay and at 10 Gbit/s, same job
SIM_BWS="0 1 10 25" sbatch scripts/nanogpt_slowlink.sbatch
```

With `--sim-bandwidth-gbps B`, `train_ddp.py` waits for the GPU to finish each all-reduce and then sleeps for
`2(N-1)/N x bytes / B` (plus `--sim-latency-us`). That is the per-GPU traffic of a ring all-reduce on a link of that
speed, with **no overlap with compute and no contention**. Report it as "modeled 10 Gbit/s link", not as a measured
network. At the default 0 the trainer is unchanged. The modeled delay is recorded per run in `runs.jsonl`
(`sim_link.modeled_delay_s_total`).

The wait matters: the first smoke test (job 62006046) slept without it, and the CPU's sleep hid behind GPU work
already queued, so the 10 Gbit/s run was no slower than plain DDP. The wait also turns off DDP's usual overlap of
communication with the backward pass, which costs a little time of its own. So compare DDP with PowerSGD **on the
same modeled link** (that is what `runs` in `tools/summarize_experiments.py` does), not a 10 Gbit/s run with a run on
no modeled link.

## 4. Larger NanoGPT

```bash
SIZE=large MAX_STEPS=50 EVAL=50 sbatch -q debug -t 00:15:00 scripts/nanogpt_large.sbatch   # timing check
SIZE=large sbatch scripts/nanogpt_large.sbatch                                              # DDP, r2, r4, 1000 steps
SIZE=medium sbatch scripts/nanogpt_large.sbatch
SIZE=large sbatch -N 2 scripts/nanogpt_large.sbatch                                         # 2 nodes
SIZE=large PROFILE_STEP=100 sbatch -N 4 scripts/nanogpt_large.sbatch                        # 16 GPUs, profile step 100
```

The 16-GPU job costs 4x the node-hours of a 1-node job, so it is the one most likely to exceed 2 node-hours: price it
from the timing check and agree on it first. `PROFILE_STEP` records one step on rank 0 with `torch.profiler`
(`profile_table.txt`, `trace_rank0.json` in the run folder), which shows how much of a step is compute and how much is
all-reduce; it works with any `-N`.

`medium` is 8 layers, width 512 (about 25M parameters, about 100 MB gradient); `large` is 12 layers, width 768 (about
85M, about 340 MB). From the timing check's median step time, set `-t` to about 3 x 1000 steps x step time plus 10
minutes, and check the node-hours before submitting (2-node jobs count double). Shakespeare is about 1 MB of text, so
these models overfit early: compare step time and bytes first, validation loss only with that caveat. 2-node jobs have
landed on 40 GB A100s, so compare step times within a job, not 1-node against 2-node.

## 5-8. Paper code: scaling and Gloo

`perlmutter/submit_scaling.sh` submits any slice of the scaling grid with short time limits, using the same run names
and folders as `submit_paper.sh`, so finished runs (`DONE`) and queued runs are skipped. It turns on a 1 Hz
`nvidia-smi` CSV per node (`GPU_MONITOR=1`), because Slurm's GPU accounting is unreliable for one-minute jobs. Always
dry-run first: it lists the jobs and the node-hour cap.

```bash
DRY_RUN=1 BACKENDS=nccl WORKERS="8 16" ./perlmutter/submit_scaling.sh

# 5. matched NCCL baseline at 8 and 16 GPUs (SGD and Rank 2, 10 epochs, seed 1)
BACKENDS=nccl WORKERS="8 16" ./perlmutter/submit_scaling.sh

# 6. rest of the scaling curve, both backends
BACKENDS="nccl gloo" WORKERS="1 2 4" ./perlmutter/submit_scaling.sh

# 7. more seeds for the Gloo comparison
BACKENDS=gloo WORKERS="8 16" SEEDS="2 3" ./perlmutter/submit_scaling.sh

# 8. full 300-epoch runs under Gloo on 16 GPUs: time to accuracy, comparable to Table 3 (NCCL)
DRY_RUN=1 GROUP=gloo16_full BACKENDS=gloo WORKERS=16 SEEDS="1 2 3" EPOCHS=300 TIME=00:30:00 ./perlmutter/submit_scaling.sh
```

Estimate for 8: the measured Gloo batch times (72.1 ms SGD, 38.4 ms Rank 2 at 16 GPUs) x about 24 batches per epoch x
300 epochs is about 9 and 5 minutes of training, plus about 2 minutes of evaluation, so about 11 and 7 minutes per job
and about 3.6 node-hours for all six. A different `EPOCHS` needs a different `GROUP`, because the run name does not
include the epoch count.

`PRESETS` takes a `;`-separated list (`PRESETS="SGD;Rank 2;Rank 4"`), and `TASK=lm` runs the WikiText-2 LSTM instead.

## LSTM tokenizer (issue #20)

The Table 3 LSTM runs tokenize WikiText-2 by whitespace (vocabulary 28,913); the original code used spaCy through
torchtext's legacy `Field` (28,869). `LM_TOKENIZER=spacy` restores the original tokenization; the default is unchanged.
On a laptop, spaCy 3.8's English tokenizer applied this way gives exactly 28,869 tokens. One SGD run, otherwise identical
to Table 3 (16 GPUs, NCCL, 90 epochs, seed 1):

```bash
module load pytorch
export PYTHONUSERBASE=$SCRATCH/powersgd/pyuser_spacy        # keeps spaCy out of ~/.local
pip install --user spacy "numpy==$(python -c 'import numpy; print(numpy.__version__)')"   # don't upgrade numpy
export PYTHONPATH=$SCRATCH/powersgd/pyuser_spacy/lib/python3.12/site-packages   # how the jobs find spaCy; sbatch passes it on
source perlmutter/env.sh                                    # what every job runs; also sets DATA, which the check reads
(cd paper-code && LM_TOKENIZER=spacy python -c "import os; from tasks.language_modeling import _get_dataset; \
  t = _get_dataset('wikitext2', os.path.join(os.environ['DATA'], 'data', 'wikitext2'))[0]; \
  print(len(set(t) - {'<unk>', '<pad>'}) + 2)")             # must print 28869
DRY_RUN=1 GROUP=lm16_spacy TASK=lm PRESETS=SGD BACKENDS=nccl WORKERS=16 EPOCHS=90 TIME=00:15:00 ./perlmutter/submit_scaling.sh
LM_TOKENIZER=spacy GROUP=lm16_spacy TASK=lm PRESETS=SGD BACKENDS=nccl WORKERS=16 EPOCHS=90 TIME=00:15:00 ./perlmutter/submit_scaling.sh
```

The job log prints `LM tokenizer: spacy` and `LM vocabulary: 28869 tokens` once per rank; check both, and `scancel` the
job if either is wrong. Run this from `$SCRATCH/powersgd`, and submit any other jobs (the scaling runs) from a shell where
`PYTHONPATH` and `LM_TOKENIZER` are not set.

`PYTHONUSERBASE` alone is not enough: `module load pytorch` (inside `perlmutter/env.sh`, which every job sources) resets
it, so the job does not find spaCy. `env.sh` keeps an existing `PYTHONPATH`, which is why the commands above set it to the
`site-packages` folder (Python 3.12 in the current module). This is how job 62321105 ran; the result is in
`results/paper_reproduction/table3_results.md`.

## 10. ResNet-18 with our own trainer

The scripts already exist (`scripts/time_epoch_1node.sh`, `scripts/tier1_resnet18_1node.sbatch`,
`scripts/tier3_resnet18_2node.sbatch`); their time limits are placeholders, so time an epoch first.

```bash
salloc -N 1 -C gpu -G 4 -q interactive -t 00:20:00 -A $SBATCH_ACCOUNT
bash scripts/time_epoch_1node.sh        # 2 epochs each of DDP and PowerSGD rank 2; prints seconds per epoch; then exit
EPOCHS=30 sbatch -t <limit> scripts/tier1_resnet18_1node.sbatch     # DDP vs PowerSGD rank 1, 2, 4 on 4 GPUs
```

Set `<limit>` (HH:MM:SS) to about 4 configs x 15 x the 2-epoch wall time the timing script prints, plus 10 minutes. On
`master` the tier scripts still have an `-A` line; `SBATCH_ACCOUNT` overrides it (sbatch lets environment variables
override `#SBATCH` lines). The 2-node `tier3_resnet18_2node.sbatch` (DDP vs rank 2 on 8 GPUs) is optional and costs 2x
per hour.

This trainer uses a 30-epoch cosine schedule with batch 128 per GPU, not the paper's 300-epoch schedule, so its
accuracy is not comparable with Table 3. What it adds is the same comparison as NanoGPT (same hooks, byte counting and
timing) on a CNN: compare DDP and PowerSGD within the job with `summarize_experiments.py runs --match resnet18`.

## 11. Tensor parallelism

`train_tensor.py` splits the unchanged NanoGPT across 2 or 4 GPUs of a node (Megatron-style: attention and MLP split
by columns then rows, two activation all-reduces per block each way) and uses data parallelism across the
tensor-parallel groups. `train_ddp.py` and `models.py` are not touched; the trainer imports the same NanoGPT task, so
`--tp-size 1` is plain data parallelism. See [`tensor_parallelism.md`](tensor_parallelism.md) for the design.

**Correctness first.** On an interactive node:

```bash
bash scripts/smoke_tp.sh
```

It prints PASS / FAIL for: tp 1 reproduces `train_ddp.py`; the validation loss before training matches the unsplit
model at tp 2 and 4 (the split forward pass is exact); with dropout off, tp 2 and 4 train like the unsplit model (the
backward pass), and the loss really dropped; and the counted tensor- and data-parallel bytes equal their formulas
exactly. Do not run the batch job unless all of them pass.

The loss checks use the real Shakespeare data, and each split run is compared with an unsplit run with the same number
of data-parallel replicas and the same per-replica batch (tp 2 on 4 GPUs against tp 1 on 2 GPUs; tp 4 on 4 GPUs against
tp 1 on 1 GPU), so both see identical batches. The first version of this test (job 62006046) did neither: on random
tokens every run ends at the loss floor ln 65 = 4.174, so matching final losses proved nothing, and tp 1 and tp 2 were
scored on different validation batches.

**tp must divide the number of attention heads.** The 6-head model in `results/` splits 2 ways, not 4. tp 4 runs use
12 heads (`N_HEAD=12`: same parameter count, head width 32) with their own 12-head tp 1 baseline.

```bash
sbatch scripts/nanogpt_tp.sbatch              # tp1 ddp, tp1 r4, tp2 ddp, tp2 r4 (6 heads); 2000 steps each
sbatch -N 2 scripts/nanogpt_tp.sbatch         # the same on 2 nodes: data parallelism crosses the nodes
N_HEAD=12 sbatch scripts/nanogpt_tp.sbatch    # tp1 ddp, tp1 r4, tp4 ddp with 12 heads (adds tp4 r4 on 2 nodes)
```

Every config gets the same global batch (64 sequences per GPU; per tensor-parallel group that is 64 x tp). Expected,
computed from the model shapes, per GPU per step: tp 1 sends 43.2 MB of gradients; tp 2 sends 21.9 MB of gradients
(each GPU holds about half the parameters) plus 1.21 GB of activations (4 x 6 layers x 128 x 256 x 384 x 4 bytes).
PowerSGD shrinks only the gradient part. The `runs` summary and the `bars` plot show both parts.

## After the runs: copy, then summarize

`perlmutter/bundle_results.sh` copies the outputs (never moves them), adds `sacct` job and GPU accounting files, redacts
the scratch path, user name and Slurm account in the copies, and writes a `.tgz`:

```bash
# NanoGPT jobs (run folders, the shared runs.jsonl, job logs, nvidia-smi CSVs)
bash perlmutter/bundle_results.sh nanogpt_next <jobid1>,<jobid2> \
  results/runs/*_<jobid1> results/runs/*_<jobid2> results/runs.jsonl logs/*_<jobid1>.out logs/*_<jobid2>.out logs/gpu_<jobid1>_* logs/gpu_<jobid2>_*

# paper-code jobs
bash perlmutter/bundle_results.sh scaling_next <jobid>,<jobid>,... results/scaling results/slurm-logs/scaling_*
```

Then, on your laptop: `scp <user>@perlmutter.nersc.gov:<your scratch>/<name>.tgz ~/Downloads/`, extract into a new
folder, and run the check line the script prints before committing anything.

```bash
python tools/summarize_experiments.py runs --jsonl <extracted>/results/runs.jsonl --match '_<jobid>$'
python tools/summarize_experiments.py paper <extracted>/results/scaling/*
python tools/summarize_experiments.py gpu <extracted>/logs/gpu_<jobid>_*.csv
```

`runs` compares each run with the data-parallel DDP / fp32 run on the same modeled link (or none) in the same job, with
the same seed, model size and step count; the full table above it has every run's absolute step time and its
data-parallel and tensor-parallel bytes, including DDP with and without the link.
`paper` compares each method with SGD in the same task, backend, GPU count, seed and epoch count, and gives
mean [min, max] wherever a setting has more than one seed.

Figures (needs matplotlib; on Perlmutter run them after `module load pytorch`):

```bash
python tools/plot_experiments.py curves  --runs-dir <extracted>/results/runs --match '_<jobid>$' --out figures/<name>_curves.png
python tools/plot_experiments.py curves  --runs-dir <extracted>/results/runs --match '_<jobid>$' --x time --out figures/<name>_vs_time.png
python tools/plot_experiments.py bars    --jsonl <extracted>/results/runs.jsonl --match '_<jobid>$' --out figures/<name>_bars.png
python tools/plot_experiments.py seeds   --jsonl <extracted>/results/runs.jsonl --match 'gpt_.*_s[123]_1node' --out figures/seeds.png
python tools/plot_experiments.py scaling <extracted>/results/scaling/* --out figures/scaling.png
```

`curves --x time` is the time-to-accuracy view; `bars` shows step time and bytes per step (tensor-parallel bytes stacked
on gradient bytes); `seeds` shows each seed and the mean per configuration; `scaling` shows time per batch and the
communication share of a batch against GPU count, one line per method and backend (dashed = Gloo).

## Reporting rules

- One seed is indicative. Report spreads once there are seeds 2 and 3.
- `comm_bytes_per_step` and `bits` are the logical payload handed to all-reduce per GPU, not wire traffic.
- fp8 is emulated, and the slow link is a model; say so wherever those numbers appear.
- Gloo on Perlmutter is a slower software path on a fast network, not the paper's 10 Gbit/s Ethernet.
- Compare step times within a job. 1-node and 2-node jobs have run on different A100 models (80 GB and 40 GB).
- A faster batch is not faster training: use experiment 8 (or best validation loss against wall time) for that claim.
- Tensor-parallel bytes are activation traffic inside a node; do not add them to the gradient bytes when talking about
  what PowerSGD compresses.

## Closing checklist

Superseded by [`FINAL_CHECKLIST.md`](FINAL_CHECKLIST.md), which tracks the merges, the experiments still open
(5-8 above, and the LSTM tokenizer), the documents to update and the deck fixes.

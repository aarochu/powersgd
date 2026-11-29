# Final checklist (before the final presentation)

Updated 2026-11-29. **Everything left is Nayan's (`NayanY176`).** Aaron's side is finished: every experiment he ran
is in a PR with its results, the docs are updated in those PRs, and PR #25 is reviewed. Tick a box only after checking
it against a committed file, not against this list.

## Done (Aaron)

- [x] Experiments 1-4, 10 and 11 run, verified and written up (`results/EXPERIMENTS.md`). All 58 runs in `runs.jsonl`
      were recomputed from their raw files with 0 mismatches; Nayan's agent re-derived every README number independently.
- [x] Both review rounds from Nayan fixed in #24 and #7 (slow-link per-step delays 0.52 / 0.89 ms, remainders, rounding).
- [x] README (#7): follow-up results table, takeaway, not-run list, layout. `results/README.md`, `RESULTS.md` and
      `MANIFEST.md` (#7) point to `results/EXPERIMENTS.md`; job 60623330's 0:19:58 is confirmed by `sacct`.
- [x] `docs/NEXT_EXPERIMENTS.md` (#10): status table (1-4, 9-11 done with links; 5-8 not run).
- [x] `docs/tensor_parallelism.md` (#10): measured numbers.
- [x] PR #25 reviewed and approved: gradient sizes, accuracy averaging (1/12,000 steps), LR x16, the redacted archive
      (no identifiers; reproduces `per_run.md` and the Table 3 part of `summary.md`) and the regenerated deck all check out.

## 1. Review and merge (Nayan, issue #22)

Merge in this order. Each PR's description lists what it changes; review the latest commit on the branch.

- [ ] **#7** `docs/readme-gitignore`: README with the new results, `.gitignore`, redaction of cluster identifiers.
- [ ] **#8** `results/gloo-scaling`: Gloo runs, 8 and 16 GPUs.
- [ ] **#9** `experiments/next-steps`: experiment scripts, the slow-link fix, the summarize tool.
- [ ] **#10** `experiments/tensor-parallel`: `train_tensor.py`, plotting tool, measured TP numbers, this checklist.
      **Its base is `experiments/next-steps`, not `master`.** After #9 merges, check that GitHub retargeted #10 to
      `master` (it does so only if the #9 branch is deleted on merge); if not, change the base by hand before merging.
- [ ] **#24** `results/batch-1125`: every result from the Nov 25-26 batch. Merging it closes #12-#15, #18, #19.
- [ ] **#25** `presentation-fact-check`: approved by Aaron. Optionally drop the tool-credit line from its description.

After merging:

- [ ] `git log --oneline -15 origin/master` shows all six merges.
- [ ] #12, #13, #14, #15, #18, #19 show as closed.
- [ ] Syntax check on `master` (no GPU needed): `python -m py_compile train_ddp.py train_tensor.py models.py tools/*.py`
      and `bash -n scripts/*.sh scripts/*.sbatch perlmutter/*.sh`.
- [ ] `git grep -n -E '/pscratch/sd|<allocation ID>|<cluster user name>'` on `master` returns nothing (fill in the two
      identifiers locally; don't commit them).
- [ ] Links resolve on GitHub: README → `results/EXPERIMENTS.md` and each results folder; `NEXT_EXPERIMENTS.md` status
      table; `results/EXPERIMENTS.md` → `gloo_scaling/` (link it once #8 is in; it is plain text now).
- [ ] **Decide on git history:** older commits still contain the scratch path, user name and allocation ID
      (`results/organized/*/_provenance.json` and the old Table 3 archive). Accept it, or rewrite history before the repo
      is shared further. A rewrite changes every SHA, so do it last, if at all.

## 2. Open experiments (Nayan): run, or label "not run"

Ask Aaron before submitting anything over 2 node-hours.

- [ ] **#16** scaling grid (matched NCCL baseline for the Gloo runs, 1/2/4 GPUs, more Gloo seeds):
      `perlmutter/submit_scaling.sh`, commands in `docs/NEXT_EXPERIMENTS.md` sections 5-7. Dry-run first. If skipped,
      the Gloo slide says "no matched NCCL baseline".
- [ ] **#17** 300-epoch Gloo runs, time to accuracy: about 3.6 node-hours, **needs agreement**. Section 8. If skipped,
      say "time to accuracy not measured" wherever the Gloo speedup appears.
- [ ] **#20** LSTM tokenizer: test spaCy on Perlmutter, or write down why not. The deck already says "most likely ...
      not tested directly" (#25).
- [ ] **#21** charged hours and remaining allocation: check Iris. Known by elapsed time (`sacct`): Table 3 36.9
      GPU-hours; first NanoGPT round 7.2 GPU-hours; Gloo 0.21 node-hours; Nov 25-26 batch about 7.7 node-hours.
- [ ] Anything new: bundle with `perlmutter/bundle_results.sh`, add a folder with a README (as in `results/gloo_scaling/`)
      and a row in `results/EXPERIMENTS.md`, and update the status table in `docs/NEXT_EXPERIMENTS.md`.
- [ ] Anything not run is labeled "not run", with the reason, in the deck and the report.

## 3. Results for the deck (headline and the caveat that goes with it)

Every number is in the named folder's README (or `results/paper_reproduction/table3_results.md`).

| Experiment | Folder | Headline | Caveat |
|---|---|---|---|
| Table 3 reproduction | `paper_reproduction/` | CIFAR-10: SGD 94.1%, Rank 2 94.4%, Rank 4 94.5%; Rank 2 13% slower per batch on NCCL; LSTM perplexity 99.6 (SGD) vs paper 91 | 3 seeds, 16 GPUs; LSTM gap open (#20) |
| First NanoGPT runs | `organized/` | PowerSGD 59-156x less data, 4-13% slower per step | seed 1 only |
| Gloo backend | `gloo_scaling/` | Rank 2 about half the time per batch of SGD (-50% at 8 GPUs, -47% at 16) | 10 epochs, 1 seed; slower software backend, not a slow link; no matched NCCL baseline |
| Smoke tests | `smoke_tests/` | found and fixed two bugs before the batch jobs | not results |
| Seeds | `nanogpt_seeds/` | 1 node: DDP 1.481 [1.475, 1.488], rank 4 1.509, rank 2 1.765, rank 1 2.307 | DDP overfits after step 750; seed 1 on 80 GB GPUs, seeds 2-3 on 40 GB |
| Precision | `nanogpt_precision/` | fp16/bf16 halve the data, no loss change; rank 4 on fp16 sends 117x less than DDP fp32 | fp8 is emulated; 1 seed |
| Modeled slow link | `nanogpt_slowlink/` | PowerSGD steps 32-34% faster at 10 Gbit/s, but DDP reaches its best loss sooner (101 s vs 185 s for rank 4) | a model, not a measured network; 1 seed |
| Larger models | `nanogpt_large/` | rank 4 overhead +12% / +7.3% / +3.7% at 10.8M / 25M / 85M; at 16 GPUs the all-reduce is 2.5% of GPU kernel time | 1 seed; models overfit; profile is one step on one rank |
| ResNet-18, our trainer | `resnet18_ddp/` | DDP 92.54%, rank 4 91.88%, rank 2 91.09%, rank 1 87.33%; 15-46% slower per step | 30 epochs, not comparable with Table 3; 1 seed |
| Tensor parallelism | `nanogpt_tp/` | TP moves 28x (tp2) to 56x (tp4) more data; PowerSGD only shrinks the gradient part | 1 seed; tp4 needs 12 heads; activation traffic stays on NVLink |

- [ ] Each row is on a slide or deliberately left out.
- [ ] The takeaway is the same everywhere (it is in the README): PowerSGD cuts gradient traffic by 59-243x, but on
      Perlmutter's fast network communication is a small share of the step, so it is slower per step, and even on a
      modeled 10 Gbit/s link DDP reaches its best loss sooner for this model. Slower networks and larger models are the
      outlook, not a measured result.

## 4. Deck and report (Nayan)

- [ ] Every number checked against its source file.
- [ ] NanoGPT gradient: "about the same as ResNet-18 (43 MB vs 45 MB)", not "the same". ResNet-18 44.70 MB, NanoGPT
      43.18 MB per step.
- [ ] LSTM gradient 115.9 MB. [in #25]
- [ ] NanoGPT step time vs DDP (1 node, seed 1): rank 1 +4.0%, rank 2 +6.8%, rank 4 **+12.6%**.
- [ ] Table 3 GPU-hours are elapsed x GPUs (36.9), not charged. [in #25]
- [ ] Rank 2's 135.8x is the same in Table 3 (135.84), our ResNet-18 run and the Gloo runs.
- [ ] Midterm "future work" slides: answered by a results folder above, or marked "not run" (#16, #17, #20).
- [ ] Every figure is a committed PNG (`results/*/figures/`, `results/paper_reproduction/*.png`) or regenerated with
      `tools/plot_experiments.py` from committed files.
- [ ] Labels where needed: "1 seed", "emulated fp8", "modeled 10 Gbit/s link", "elapsed, not charged", GPU type when
      step times are compared across jobs.
- [ ] Units: MB = 10^6 bytes; "logical bytes handed to all-reduce, not wire traffic".
- [ ] Report (if separate): same numbers and caveats, plus which script produced which folder (each results README
      names it).

## 5. Close out

- [ ] Close #22 (merges) and #23 (close-out) once sections 1-4 are done.
- [ ] Aaron and Nayan both agree the deck has no number that is not in a committed file.

# Final checklist (before the final presentation)

Updated 2026-11-30. Aaron took over the remaining work on 2026-11-30 and ran #16, #17 and #20 (one batch, 31 jobs).
Tick a box only after checking it against a committed file, not against this list.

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

## 1. Review and merge (issue #22): done

Merge in this order. Each PR's description lists what it changes; review the latest commit on the branch.

- [x] **#7** `docs/readme-gitignore`: README with the new results, `.gitignore`, redaction of cluster identifiers.
- [x] **#8** `results/gloo-scaling`: Gloo runs, 8 and 16 GPUs.
- [x] **#9** `experiments/next-steps`: experiment scripts, the slow-link fix, the summarize tool.
- [x] **#10** `experiments/tensor-parallel`: `train_tensor.py`, plotting tool, measured TP numbers, this checklist.
      **Its base is `experiments/next-steps`, not `master`.** After #9 merges, check that GitHub retargeted #10 to
      `master` (it does so only if the #9 branch is deleted on merge); if not, change the base by hand before merging.
- [x] **#24** `results/batch-1125`: every result from the Nov 25-26 batch. Merging it closes #12-#15, #18, #19.
- [x] **#25** `presentation-fact-check`: approved by Aaron. Optionally drop the tool-credit line from its description.

After merging:

- [x] `git log --oneline -15 origin/master` shows all six merges.
- [x] #12, #13, #14, #15, #18, #19 show as closed.
- [x] Syntax check on `master` (no GPU needed): `python -m py_compile train_ddp.py train_tensor.py models.py tools/*.py`
      and `bash -n scripts/*.sh scripts/*.sbatch perlmutter/*.sh`.
- [x] `git grep -n -E '/pscratch/sd|<allocation ID>|<cluster user name>'` on `master` returns nothing (fill in the two
      identifiers locally; don't commit them). Checked 2026-11-30 at e6f1932: the only match is this line's own pattern;
      the new logs in the Nov 30 batch are clean too.
- [x] Links resolve on GitHub: README → `results/EXPERIMENTS.md` and each results folder; `NEXT_EXPERIMENTS.md` status
      table; `results/EXPERIMENTS.md` → `gloo_scaling/` (link it once #8 is in; it is plain text now).
- [x] **Decide on git history:** older commits still contain the scratch path, user name and allocation ID
      (`results/organized/*/_provenance.json` and the old Table 3 archive). **Decided: accept it, no rewrite** (a rewrite
      changes every SHA and breaks the PR links).

## 2. Open experiments: run 2026-11-30

Ask Aaron before submitting anything over 2 node-hours.

- [x] **#16** scaling grid: 24 jobs, 0.93 node-hours, `results/scaling_grid/`.
- [x] **#17** 300-epoch Gloo runs (agreed): 6 jobs, 4.07 node-hours, `results/gloo_full/`. Rank 2 reaches 93% in 0.72x
      SGD's time, all 3 seeds, so the takeaway now says compression pays off under Gloo.
- [x] **#20** LSTM tokenizer: 1 job, 0.26 node-hours; SGD 93.9 with spaCy (1 seed), in
      `results/paper_reproduction/table3_results.md`. The deck's "not tested directly" must change to the measured result.
- [x] **#21** charged hours and remaining allocation, from Iris on 2026-12-01, in `results/EXPERIMENTS.md` ("Compute
      used"): charged 27 (Aaron, 22 before the Nov 30 batch) and 26 (Nayan); 23 of 50 and 74 of 100 left per user.
      Elapsed (`sacct`): Table 3 36.9 GPU-hours; first NanoGPT round 7.2 GPU-hours; Gloo 0.21 node-hours; Nov 25-26 batch
      about 7.7 node-hours; Nov 30 batch 5.27 node-hours.
- [x] Anything new: bundle with `perlmutter/bundle_results.sh`, add a folder with a README (as in `results/gloo_scaling/`)
      and a row in `results/EXPERIMENTS.md`, and update the status table in `docs/NEXT_EXPERIMENTS.md`.
- [x] Anything not run is labeled "not run", with the reason, in the README and `results/EXPERIMENTS.md`; the deck
      follows `presentation/FINAL_FACTS.md`.

## 3. Results for the deck (headline and the caveat that goes with it)

Every number is in the named folder's README (or `results/paper_reproduction/table3_results.md`).

| Experiment | Folder | Headline | Caveat |
|---|---|---|---|
| Table 3 reproduction | `paper_reproduction/` | CIFAR-10: SGD 94.1%, Rank 2 94.4%, Rank 4 94.5%; Rank 2 13% slower per batch on NCCL; LSTM perplexity 99.6 (SGD) vs paper 91 | 3 seeds, 16 GPUs; most of the LSTM gap is the tokenizer (#20) |
| First NanoGPT runs | `organized/` | PowerSGD 59-156x less data, 4-13% slower per step | seed 1 only |
| Gloo backend, 10 epochs | `gloo_scaling/`, `scaling_grid/` | Rank 2 41-50% faster per batch under Gloo from 2 GPUs up; with NCCL it is slower at every size (+34% to +4.5%) | 10 epochs; 3 seeds only for Gloo at 8 and 16 GPUs; slower software backend, not a slow link |
| Gloo backend, 300 epochs | `gloo_full/` | Rank 2 reaches 93% in 0.72x SGD's time under Gloo, 1.04x on NCCL | 3 seeds, 16 GPUs; slower software backend, not a slow link |
| LSTM tokenizer | `paper_reproduction/table3_results.md` | spaCy: SGD 93.9 vs whitespace 99.6 vs paper 91 | 1 seed, SGD only |
| Smoke tests | `smoke_tests/` | found and fixed two bugs before the batch jobs | not results |
| Seeds | `nanogpt_seeds/` | 1 node: DDP 1.481 [1.475, 1.488], rank 4 1.509, rank 2 1.765, rank 1 2.307 | DDP overfits after step 750; seed 1 on 80 GB GPUs, seeds 2-3 on 40 GB |
| Precision | `nanogpt_precision/` | fp16/bf16 halve the data, no loss change; rank 4 on fp16 sends 117x less than DDP fp32 | fp8 is emulated; 1 seed |
| Modeled slow link | `nanogpt_slowlink/` | PowerSGD steps 32-34% faster at 10 Gbit/s, but DDP reaches its best loss sooner (101 s vs 185 s for rank 4) | a model, not a measured network; 1 seed |
| Larger models | `nanogpt_large/` | rank 4 overhead +12% / +7.3% / +3.7% at 10.8M / 25M / 85M; at 16 GPUs the all-reduce is 2.5% of GPU kernel time | 1 seed; models overfit; profile is one step on one rank |
| ResNet-18, our trainer | `resnet18_ddp/` | DDP 92.54%, rank 4 91.88%, rank 2 91.09%, rank 1 87.33%; 15-46% slower per step | 30 epochs, not comparable with Table 3; 1 seed |
| Tensor parallelism | `nanogpt_tp/` | TP moves 28x (tp2) to 56x (tp4) more data; PowerSGD only shrinks the gradient part | 1 seed; tp4 needs 12 heads; activation traffic stays on NVLink |

- [ ] Each row is on a slide or deliberately left out.
- [ ] The takeaway is the same everywhere: the README's "Takeaway" paragraph, copied into `presentation/FINAL_FACTS.md`
      and the summary slide. PowerSGD cuts gradient traffic by 59-310x; on NCCL it is slower per step and no faster to
      accuracy (1.04x); under the slower Gloo backend it reaches 93% in 0.72x SGD's time; a real slow network and larger
      models remain the outlook.

## 4. Deck and report

`presentation/FINAL_FACTS.md` lists every slide's numbers with their source files, and
`presentation/PowerSGD_final_draft.pptx` (`python presentation/make_slides.py --final`) is the draft built from it: the
reproduction slides with the fixes below, plus the extension slides. A script check found no number on any of its 28
slides that is missing from `FINAL_FACTS.md`. The draft is for Aaron and Nayan to review together; the boxes below are
ticked for the draft.

- [x] Every number checked against its source file (`FINAL_FACTS.md`). Open item: the paper's hardware and PyTorch 1.1
      on the setup slide come from the paper, not a repository file; check them against the paper or drop them.
- [x] NanoGPT gradient: "about the same as ResNet-18 (43 MB vs 45 MB)", not "the same". ResNet-18 44.70 MB, NanoGPT
      43.18 MB per step.
- [x] LSTM gradient 115.9 MB. [in #25]
- [x] NanoGPT step time vs DDP (1 node, seed 1): rank 1 +4.0%, rank 2 +6.8%, rank 4 **+12.6%**.
- [x] Table 3 GPU-hours are elapsed x GPUs (36.9), not charged. [in #25]
- [x] Rank 2's 135.8x is the same in Table 3 (135.84), our ResNet-18 run and the Gloo runs.
- [x] Midterm "future work" slides: answered by a results folder above (#16, #17 and #20 have all run).
- [x] Every figure is a committed PNG (`results/*/figures/`, `results/paper_reproduction/*.png`) or regenerated with
      `tools/plot_experiments.py` from committed files.
- [x] Labels where needed: "1 seed", "emulated fp8", "modeled 10 Gbit/s link", "elapsed, not charged", GPU type when
      step times are compared across jobs.
- [x] Units: MB = 10^6 bytes; "logical bytes handed to all-reduce, not wire traffic".
- [ ] Report (if separate, not started): same numbers and caveats, plus which script produced which folder (each results README
      names it).

## 5. Close out

- [ ] Close #22 (merges) and #23 (close-out) once sections 1-4 are done.
- [ ] Aaron and Nayan both agree the deck has no number that is not in a committed file.

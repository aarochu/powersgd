# Final presentation: facts per slide

Every number on a slide must appear here, with the committed file it comes from. If a number is not in this file, it
does not go on a slide. Paths are relative to the repository root. "Elapsed" hours are `sacct` elapsed time, not charged
hours. MB = 10^6 bytes; byte counts are the logical payload handed to all-reduce per GPU, not wire traffic.

Written 2026-11-30 from `master` plus the Nov 30 batch (#16, #17, #20). The deck draft built from this file is
`presentation/PowerSGD_final_draft.pptx` (`python presentation/make_slides.py --final`).

## Summary sentence (README "Takeaway"; the summary slide says exactly this)

> PowerSGD cuts gradient traffic by 59-310x in every data-parallel setting we ran. On Perlmutter's fast network (NCCL), communication is
> a small share of each step, so PowerSGD is slower per step and no faster to accuracy: on CIFAR-10 with 16 GPUs, Rank 2
> reaches 93% in 1.04x SGD's time. When communication is slow, compression pays off: with the slower Gloo backend on the
> same 16 GPUs, Rank 2 takes 42% less time per batch and reaches 93% in 0.72x SGD's time, in all 3 seeds. For NanoGPT on
> a modeled 10 Gbit/s link, PowerSGD's steps are faster but DDP still reaches its best loss sooner, because this small
> model needs more PowerSGD steps. Gloo on Perlmutter is a slower software backend, not a slow network; a real slow
> network and larger models remain the outlook.

Source: `README.md`, section "Takeaway". 59x: NanoGPT rank 4 (`results/RESULTS.md`, row `gpt_powersgd_r4_1node`); 310x:
Table 3 LSTM Rank 1 (`table3_results.md`, finding 2). Under tensor parallelism PowerSGD shrinks only the gradient part,
by 45x (tp 2) and 32x (tp 4) (`results/nanogpt_tp/README.md`, second results bullet), which is why the range says
"data-parallel". 1.04x and 0.72x: `results/gloo_full/README.md`, "Time to accuracy". 42%: same file, "Time per batch".

---

## Part 1: paper reproduction (Nayan; existing slides 1-15 of `make_slides.py`)

### Title
- Claim: none. Names: Nayan Yadav and Aaron Chu (the final deck has both).

### The problem: communication in data-parallel training
- Claim: every step, every GPU exchanges its whole gradient.
- Numbers: ResNet-18 gradient 44.7 MB per step (slide: 45 MB); LSTM 115.9 MB per step (slide: 116 MB).
- Source: `results/paper_reproduction/table3_results.md`, introduction ("Gradient size per step").
- Caveat: MB = 10^6 bytes, logical bytes.

### PowerSGD method
- Claim: send a rank-r approximation P·Qᵀ of each layer's gradient; ranks 1, 2, 4.
- Numbers: none measured. Figure: `presentation/figures/fig1_method.png`.

### The paper's three claims
- Numbers (the paper's, as listed in our Table 3 "Paper" columns): CIFAR-10 Rank 2 94.4% vs SGD 94.3%; LSTM Rank 4 91 vs
  SGD 91; MB/epoch SGD 1023 vs Rank 2 8 on ResNet-18; LSTM SGD 7730 vs Rank 4 64; time per batch vs SGD -23% (ResNet-18
  Rank 2) and -55% (LSTM Rank 4).
- Source: `results/paper_reproduction/table3_results.md`, both tables, "Paper" and "Paper vs SGD" columns.
- Deck fix: the card says "136× less data" for Rank 2; use **135.8x** on every slide (see Claim 2), and "about 120x"
  for LSTM Rank 4 (ours: 7882 / 65 MB per epoch; 120.4x from the runs' `bits`).

### Setup
- Numbers: 16 A100 (4 per node, 4 nodes); 3 seeds per method, 24 runs; 36.9 GPU-hours. Paper: 16 GTX Titan X (2 per
  node, 8 nodes), 10 Gbit/s Ethernet, PyTorch 1.1, 2019. Ours: PyTorch 2.13.
- Sources: PyTorch 2.13: the module path `pytorch/2.13.0` in the job logs (`results/gloo_scaling/slurm-logs/*.out`).
  The paper's hardware and PyTorch 1.1 are from the paper itself (Vogels et al., NeurIPS 2019, experimental setup), not
  from a repository file; check them against the paper before presenting, or drop them.
- Source: `table3_results.md`, introduction ("36.9 GPU-hours ... elapsed time x allocated GPUs").
- Caveat: **elapsed, not charged.**

### Claim 1: accuracy matches SGD ✓
- Numbers: CIFAR-10 SGD 94.1 [94.1, 94.1], Rank 1 93.3, Rank 2 94.4, Rank 4 94.5 (paper 94.3, 93.6, 94.4, 94.5). LSTM
  SGD 99.6 [99.4, 99.9], Rank 1 111.2, Rank 2 101.4, Rank 4 98.9 (paper 91, 102, 93, 91).
- Source: `table3_results.md`, both tables. Figure: `presentation/figures/fig2_quality.png`.
- "8-9 points" higher LSTM perplexity for every method (slides 6 and 9): `table3_results.md`, finding 3.
- Caveat: 3 seeds, mean [min, max]. "Within 0.3 points of the paper" (CIFAR-10): largest difference is Rank 1, 93.3 vs
  93.6, and SGD, 94.1 vs 94.3.
- Deck fix: the LSTM offset now has a measured explanation (see "LSTM tokenizer" in Part 2).

### CIFAR-10 and LSTM curves
- Figures: `results/paper_reproduction/curves_cifar16_cifar.png`, `results/paper_reproduction/curves_lm16_lm.png`.
- Numbers: full run about 7-8 minutes (CIFAR-10, 300 epochs) and about 3 minutes (LSTM, 90 epochs) on 16 A100s;
  learning-rate decay at epoch 150 (CIFAR-10) and epoch 60 (LSTM).
- Source: `table3_results.md`, finding 5 and "Time to accuracy" (`optimizer_decay_at_epochs` [150, 250]); LSTM decay
  epochs [60, 80] in `results/paper_reproduction/lm16_spacy/lm_sgd_w16_nccl_s1/config.json`, the same schedule as
  Table 3.

### The key comparison: PowerSGD relative to SGD
- Figure: `presentation/figures/fig3_gap_to_sgd.png`.
- Deck fix: replace "most likely comes from the data pipeline (... not tested directly)" with the measured result:
  "with the original spaCy tokenizer SGD reaches 93.9 (1 seed), which cuts the gap to the paper from 8.6 to 2.9 points".
  Source: `table3_results.md`, finding 3 and section "LSTM with the original spaCy tokenizer".

### Claim 2: 100x or more less communication ✓
- Numbers: MB/epoch SGD 1073 vs Rank 2 8 (ResNet-18); ratio **135.8x** (135.84 from `bits`: 2,574,480,844,800 /
  18,952,704,000). LSTM: Rank 1 310x less, Rank 4 about 120x less.
- Source: `table3_results.md` finding 2 (243x, 136x, 310x) and tables; exact 135.84 in `results/resnet18_ddp/README.md`
  (Results, second bullet); the same ratio in `results/gloo_full/README.md` and `results/scaling_grid/README.md`
  ("Data sent"). Figure: `presentation/figures/fig4_communication.png`.
- Caveat: logical bytes, not wire traffic; MB = 10^6 bytes. **135.8x in all three places** (Table 3, our ResNet-18 run,
  the Gloo runs).

### Claim 3: faster training ✗ on Perlmutter
- Numbers: ms/batch ResNet-18 SGD 26.2, Rank 1/2/4 28.3 / 29.6 / 33.2 (+8%, +13%, +27%); LSTM SGD 28.8, 26.5 / 27.1 /
  28.1 (-8%, -6%, -3%). Paper: -26/-23/-16% and -56/-53/-55%.
- Source: `table3_results.md`, both tables. Figure: `presentation/figures/fig5_speed.png`.
- Caveat: compare changes vs SGD, not raw ms, across hardware (Titan X vs A100).

### Why: communication is cheap on Perlmutter
- Numbers: SGD's all-reduce 6.4 ms of a 26 ms CIFAR-10 step and 4.4 ms of a 29 ms LSTM step; Rank 2's `batch.reduce`
  9.2 ms on CIFAR-10.
- Source: `table3_results.md`, finding 4; 9.2 ms: `results/paper_reproduction/summary.md`, line 6, "reduce ms" column.
  Figure: `presentation/figures/fig6_breakdown.png`.
- "About 80x": 10 Gbit/s vs 4 x 200 Gbit/s per Perlmutter GPU node (hardware specification, not a measurement; say so).
- New supporting evidence (Part 2): with Gloo, the same Rank 2 is 42% faster per batch and 0.72x to accuracy.

### GPU usage
- Numbers: ResNet-18 GPU busy 43-48%; LSTM 95-96%; memory 2.5-4.2 GB.
- Source: `table3_results.md`, introduction; per job `results/paper_reproduction/gpu_usage.txt`.
- Per-method table on the slide, from `gpu_usage.txt`: ResNet-18 GPU busy SGD 43-48%, Rank 1 44-45%, Rank 2 46%,
  Rank 4 46-48%; memory SGD 2.6 GB, Ranks 1/2/4 2.5 GB. LSTM GPU busy SGD 96% (2 of 3 seeds; Slurm has no GPU record
  for seed 3), Ranks 1/2 96%, Rank 4 95%; memory SGD 4.2 GB, Rank 1 4.1 GB, Rank 2 4.2 GB, Rank 4 4.1 GB.
- Caveat: Slurm utilization counts communication kernels as busy. "128 small images per GPU": `optimizer_batch_size`
  128 for CIFAR-10 in `paper-code/hyperparameters.md`.

### Appendix: full Table 3 results
- Every value (accuracy and perplexity mean [min, max], MB/epoch ours and paper, ms/batch ours and the paper's: CIFAR-10
  312 / 229 / 239 / 260, LSTM 300 / 131 / 141 / 134; ranges CIFAR-10 Rank 1 [93.1, 93.4], Rank 2 [94.3, 94.4], Rank 4
  [94.3, 94.7]; LSTM Rank 1 [110.5, 112.0], Rank 2 [100.9, 102.1], Rank 4 [98.3, 99.3], SGD [99.4, 99.9]; LSTM Rank 2
  39 MB/epoch, paper 38) is in `results/paper_reproduction/summary.md`, lines 5-8 and
  14-17. The footnote (SGD seeds 94.075, 94.075, 94.083; steps of 1/12,000; epoch-1 train accuracy 12.3% vs 14.7%) is
  `table3_results.md`, finding 6.

### Scorecard
- Same numbers as the claim slides above; add a row "Speedup when communication is slow (Gloo)": Rank 2 -42% per batch
  and 0.72x SGD's time to 93% (`results/gloo_full/README.md`), marked "Qualitatively (Gloo, not the paper's network)",
  since the paper's -23% was on 10 Gbit/s Ethernet.

---

## Part 2: extensions (Aaron; new slides)

### NanoGPT: DDP vs PowerSGD on one node
- Claim: PowerSGD sends 59-156x fewer bytes but is 4-13% slower per step inside an NVLink node.
- Numbers: DDP 43,183,104 bytes per step per rank (43.18 MB); rank 1 / 2 / 4: 156x / 100x / 59x less; median step time
  vs DDP **+4.0% / +6.8% / +12.6%**.
- Source: `results/RESULTS.md`, rows `gpt_powersgd_r1_1node`, `_r2_`, `_r4_` (and `README.md`, NanoGPT table); the byte
  count 43,183,104 is in `results/nanogpt_precision/README.md`, results table, and the root `README.md` NanoGPT table.
- Caveat: **1 seed**; 1 node of 4 A100-80GB; 10.8M parameters.
- Figure: `figures/step_time_and_comm.png`.
- Deck fix: NanoGPT's gradient is "**about the same as ResNet-18 (43 MB vs 45 MB)**", not "the same": 43.18 vs 44.70 MB
  (`results/resnet18_ddp/README.md`, Results, last bullet).

### NanoGPT: seeds
- Claim: the ranking holds over 3 seeds.
- Numbers: best validation loss, 1 node: DDP 1.481 [1.475, 1.488], rank 4 1.509 [1.505, 1.511], rank 2 1.765
  [1.762, 1.767], rank 1 2.307 [2.277, 2.335].
- Source: `results/nanogpt_seeds/README.md`, "Best validation loss over seeds 1-3".
- Caveat: DDP overfits after step 750; seed 1 on 80 GB GPUs, seeds 2-3 on 40 GB (**GPU type** if step times are compared).
- Figure: `results/nanogpt_seeds/figures/seeds_spread.png`.

### Gradient precision
- Claim: fp16 and bf16 halve the payload with no loss change; rank 4 on fp16 sends 117x less than DDP fp32.
- Numbers: DDP fp32 / fp16 / bf16 best loss 1.483 / 1.479 / 1.480; payload 43,183,104 vs 21,591,552 bytes; 117x.
- Source: `results/nanogpt_precision/README.md`, results table and bullets.
- Caveat: **emulated fp8** (A100 has no fp8; quantized and sent as fp32); **1 seed**.
- Figure: `results/nanogpt_precision/figures/precision_bars.png`.

### Modeled 10 Gbit/s link
- Claim: on a modeled slow link PowerSGD's steps are 32-34% faster, but DDP still reaches its best loss sooner.
- Numbers: rank 4 -32.0%, rank 2 -33.9% per step vs DDP; DDP best 1.476 after 101 s, rank 4 1.503 after 185 s.
- Source: `results/nanogpt_slowlink/README.md`, "Step time" and "Validation loss against training time".
- Caveat: **modeled 10 Gbit/s link** (a computed delay, not a measured network); **1 seed**.
- Figure: `results/nanogpt_slowlink/figures/slowlink_vs_time.png`.

### Larger models
- Claim: compression overhead shrinks with model size; at 16 GPUs the gradient all-reduce is 2.5% of GPU time.
- Numbers: rank 4 per-step overhead +12% (10.8M; +12.0-12.2% in the table), +7.3% (25M), +3.7% (85M); 85M at 16 GPUs: rank 2 +2.5%, rank 4
  +4.1%; profiled step: NCCL all-reduce 13.3 ms, 2.5% of GPU kernel time.
- Source: `results/nanogpt_large/README.md`, "Step time and data per step" and "The profiled step".
- Caveat: **1 seed**; the models overfit Shakespeare; the profile is one step on one rank.
- Figure: `results/nanogpt_large/figures/large_bars.png`.

### ResNet-18 with our trainer
- Claim: same picture on a CNN: PowerSGD is slower per step inside a node.
- Numbers: DDP 92.54%, rank 4 91.88%, rank 2 91.09%, rank 1 87.33%; per step +15.0% / +29.5% / +46.1% (ranks 1/2/4);
  rank 2 sends 135.8x less.
- Source: `results/resnet18_ddp/README.md`, "Results (one seed)".
- Caveat: **1 seed**; 30-epoch cosine schedule, not comparable with Table 3.
- Figure: `results/resnet18_ddp/figures/resnet18_bars.png`.

### Tensor vs data parallelism
- Claim: tensor parallelism moves 28-56x more data than data parallelism; PowerSGD compresses only the gradient part.
- Numbers: tp 2: 1.21 GB activations + 21.9 MB gradients per GPU per step vs 43.2 MB for data parallelism (28x); tp 4
  56x.
- Source: `results/nanogpt_tp/README.md`, results bullets.
- Caveat: **1 seed**; tp 4 uses 12 heads; activation traffic stays on NVLink inside a node.
- Figure: `results/nanogpt_tp/figures/tp_bars.png`.

### Scaling grid: NCCL vs Gloo, 1-16 GPUs (#16)
- Claim: with NCCL, Rank 2 is slower per batch at every GPU count; with the slower Gloo backend it is 41-50% faster from
  2 GPUs up.
- Numbers (ms per batch, SGD → Rank 2): NCCL 1 GPU 18.9 → 25.3 (+34%), 2: 21.8 → 26.1 (+20%), 4: 22.1 → 26.4 (+19%),
  8: 23.2 → 26.9 (+16%), 16: 28.6 → 29.8 (+4.5%). Gloo 1: 19.7 → 25.2 (+28%), 2: 45.8 → 27.1 (-41%), 4: 53.4 → 28.9
  (-46%), 8: 64.3 → 31.9 (-50%), 16: 71.7 → 37.6 (-48%). Gloo makes SGD 2.1-2.8x slower than NCCL, Rank 2 only
  1.04-1.26x.
- Source: `results/scaling_grid/README.md`, "Time per batch".
- Caveat: **10 epochs; 1 seed** except Gloo at 8 and 16 GPUs (3 seeds); **Gloo is a slower software backend, not a slow
  link**; for NCCL at 16 GPUs quote Table 3's +13% (3 seeds, 300 epochs) rather than this run's +4.5%.
- Figure: `results/scaling_grid/scaling_grid.png`.

### Gloo, 300 epochs: time to accuracy (#17)
- Claim: under Gloo, Rank 2 reaches 93% in 0.72x SGD's time, in all 3 seeds; on NCCL it takes 1.04x.
- Numbers: time to 93%: Gloo SGD 329 s [313, 352], Rank 2 236 s [214, 278]; NCCL SGD 214 s [205, 226], Rank 2 222 s
  [220, 227]. Per seed (Gloo Rank 2 / SGD): 0.86, 0.68, 0.62. Per batch: Gloo SGD 66.5 ms, Rank 2 38.2 ms (-42%). Final
  accuracy: Gloo SGD 94.3%, Rank 2 94.2%.
- Source: `results/gloo_full/README.md`, "Time to accuracy", "Time per batch and data sent", "Final accuracy"; NCCL rows
  also in `results/paper_reproduction/table3_results.md`, "Time to accuracy".
- Caveat: **3 seeds, 16 GPUs; Gloo is a slower software backend on a fast network, not the paper's 10 Gbit/s
  Ethernet**. Both methods reach 93% at epochs 151-154, right after the learning-rate drop. Rank 2 seed 1 had a
  one-off stall in epoch 1 (first test record at 36.3 s, against 1.1-1.2 s for the other seeds). Use 93%, not 94% (94% is near the final accuracy).
- Figure: `results/gloo_full/curves_gloo16_full_cifar.png`.

### LSTM tokenizer (#20)
- Claim: most of the LSTM's perplexity gap to the paper is the tokenizer.
- Numbers: SGD test perplexity with spaCy 93.9 (93.85), whitespace 99.6 [99.4, 99.9], paper 91; vocabulary 28,869 (as
  in the original) vs 28,913; the gap to the paper falls from 8.6 to 2.9 points, about two thirds (99.624 - 93.851 =
  5.77 of 8.62).
- Source: `results/paper_reproduction/table3_results.md`, "LSTM with the original spaCy tokenizer".
- Caveat: **1 seed**, SGD only; other methods not rerun.
- Figure: none (a two-row table).

### Summary
- The summary sentence at the top of this file, verbatim.

### Compute used
- Numbers (elapsed): Table 3 36.9 GPU-hours; first NanoGPT round 7.2 GPU-hours; Gloo 10-epoch 0.21 node-hours;
  Nov 25-26 batch about 7.7 node-hours; Nov 30 batch 5.27 node-hours (#16 0.93, #17 4.07, #20 0.26).
- Job counts on the slide (24, 5, 5, 13, 31): `results/EXPERIMENTS.md`, "Compute used".
- Total: about 24 node-hours (9.2 + 1.8 + 0.21 + 7.7 + 5.27, taking 4 GPUs per node for the two batches given in
  GPU-hours).
- Source: `results/EXPERIMENTS.md`, "Compute used".
- Caveat: **elapsed, not charged.** Charged hours from Iris (2026-12-01, after the Nov 30 batch) are per user, not per
  batch: Aaron 27 of 50, Nayan 26 of 100 (`results/EXPERIMENTS.md`, "Compute used"). The slide shows elapsed only.

### Not run (say so on the summary or outlook slide)
- Real fp8 (A100 has none); the spaCy LSTM for methods other than SGD; a real slow network.
- Source: `README.md`, "Caveats"; `results/EXPERIMENTS.md`.

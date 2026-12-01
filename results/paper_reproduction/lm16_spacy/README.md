# LSTM with the original spaCy tokenizer (issue #20)

Raw files for job 62321105: one WikiText-2 LSTM run, SGD, 16 GPUs, NCCL, 90 epochs, seed 1, with `LM_TOKENIZER=spacy`.
Results and caveats are in [`../table3_results.md`](../table3_results.md), section "LSTM with the original spaCy
tokenizer". Submitted with:

```bash
LM_TOKENIZER=spacy GROUP=lm16_spacy TASK=lm PRESETS=SGD BACKENDS=nccl WORKERS=16 EPOCHS=90 TIME=00:15:00 ./perlmutter/submit_scaling.sh
```

spaCy was installed outside `~/.local` and found through `PYTHONPATH`, because `module load pytorch` (run by
`perlmutter/env.sh`) resets `PYTHONUSERBASE`; see `docs/NEXT_EXPERIMENTS.md`, section "LSTM tokenizer".

| Path | Contents |
|---|---|
| `lm_sgd_w16_nccl_s1/` | `config.json`, `metrics.jsonl`, `timer_summary.json`, `DONE`, 1 Hz `nvidia-smi` CSV per node |
| `jobs.txt` | `sacct` job summary |
| `gpu_usage.txt` | `sacct` GPU accounting |
| `lm16_spacy_lm_sgd_w16_nccl_s1-62321105.out.gz` | the job log (redacted by `perlmutter/bundle_results.sh`) |

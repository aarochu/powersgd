## gloo16_full

| Task | Algorithm | GPUs | Seeds (done) | Epochs | Test acc. (%) ours | paper | Running-avg model | MB/epoch ours | paper | ms/batch ours | vs SGD | paper | reduce ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cifar | Rank 2 | 16 (gloo) | 3 (3) | 300/300 | 94.2 [94.0, 94.3] | 94.4 | 94.2 [93.9, 94.4] | 8 | 8 | 38.2 | -42% | 239 | 17.6 |
| cifar | SGD | 16 (gloo) | 3 (3) | 300/300 | 94.3 [94.3, 94.3] | 94.3 | 94.3 [94.2, 94.4] | 1073 | 1023 | 66.5 | +0% | 312 | 46.4 |


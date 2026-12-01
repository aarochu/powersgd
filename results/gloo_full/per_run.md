| Group | Task | Algorithm | Seed | GPUs | Epochs | Final test metric | MB/epoch | ms/batch | forward | backward | reduce | Run directory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gloo16_full | cifar | Rank 2 | 1 | 16 (gloo) | 300/300 | 94.17 | 7.9 | 38.62 | 4.33 | 9.71 | 17.99 | gloo16_full/cifar_rank-2_w16_gloo_s1 |
| gloo16_full | cifar | Rank 2 | 2 | 16 (gloo) | 300/300 | 93.98 | 7.9 | 37.92 | 4.33 | 9.71 | 17.31 | gloo16_full/cifar_rank-2_w16_gloo_s2 |
| gloo16_full | cifar | Rank 2 | 3 | 16 (gloo) | 300/300 | 94.34 | 7.9 | 38.18 | 4.33 | 9.71 | 17.50 | gloo16_full/cifar_rank-2_w16_gloo_s3 |
| gloo16_full | cifar | SGD | 1 | 16 (gloo) | 300/300 | 94.29 | 1072.7 | 66.29 | 4.39 | 9.79 | 46.25 | gloo16_full/cifar_sgd_w16_gloo_s1 |
| gloo16_full | cifar | SGD | 2 | 16 (gloo) | 300/300 | 94.33 | 1072.7 | 66.00 | 4.40 | 9.80 | 45.95 | gloo16_full/cifar_sgd_w16_gloo_s2 |
| gloo16_full | cifar | SGD | 3 | 16 (gloo) | 300/300 | 94.28 | 1072.7 | 67.07 | 4.39 | 9.80 | 46.93 | gloo16_full/cifar_sgd_w16_gloo_s3 |

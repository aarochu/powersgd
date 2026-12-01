| Group | Task | Algorithm | Seed | GPUs | Epochs | Final test metric | MB/epoch | ms/batch | forward | backward | reduce | Run directory |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| scaling | cifar | Rank 2 | 1 | 16 (gloo) | 10/10 | 43.07 | 7.9 | 38.36 | 4.31 | 9.73 | 17.68 | scaling/cifar_rank-2_w16_gloo_s1 |
| scaling | cifar | Rank 2 | 2 | 16 (gloo) | 10/10 | 38.74 | 7.9 | 37.65 | 4.33 | 9.69 | 17.16 | scaling/cifar_rank-2_w16_gloo_s2 |
| scaling | cifar | Rank 2 | 3 | 16 (gloo) | 10/10 | 48.00 | 7.9 | 36.67 | 4.12 | 9.08 | 16.97 | scaling/cifar_rank-2_w16_gloo_s3 |
| scaling | cifar | Rank 2 | 1 | 16 (nccl) | 10/10 | 43.68 | 7.9 | 29.84 | 4.35 | 9.69 | 9.36 | scaling/cifar_rank-2_w16_nccl_s1 |
| scaling | cifar | Rank 2 | 1 | 1 (gloo) | 10/10 | 76.26 | 128.3 | 25.21 | 4.28 | 9.65 | 5.39 | scaling/cifar_rank-2_w1_gloo_s1 |
| scaling | cifar | Rank 2 | 1 | 1 (nccl) | 10/10 | 79.09 | 128.3 | 25.32 | 4.26 | 9.63 | 5.46 | scaling/cifar_rank-2_w1_nccl_s1 |
| scaling | cifar | Rank 2 | 1 | 2 (gloo) | 10/10 | 71.71 | 64.2 | 27.09 | 4.27 | 9.64 | 7.06 | scaling/cifar_rank-2_w2_gloo_s1 |
| scaling | cifar | Rank 2 | 1 | 2 (nccl) | 10/10 | 71.25 | 64.2 | 26.06 | 4.28 | 9.67 | 5.86 | scaling/cifar_rank-2_w2_nccl_s1 |
| scaling | cifar | Rank 2 | 1 | 4 (gloo) | 10/10 | 71.69 | 31.9 | 28.85 | 4.28 | 9.64 | 8.67 | scaling/cifar_rank-2_w4_gloo_s1 |
| scaling | cifar | Rank 2 | 1 | 4 (nccl) | 10/10 | 66.18 | 31.9 | 26.45 | 4.28 | 9.62 | 6.32 | scaling/cifar_rank-2_w4_nccl_s1 |
| scaling | cifar | Rank 2 | 1 | 8 (gloo) | 10/10 | 58.17 | 15.8 | 32.31 | 4.29 | 9.65 | 11.35 | scaling/cifar_rank-2_w8_gloo_s1 |
| scaling | cifar | Rank 2 | 2 | 8 (gloo) | 10/10 | 51.88 | 15.8 | 31.99 | 4.10 | 9.06 | 12.17 | scaling/cifar_rank-2_w8_gloo_s2 |
| scaling | cifar | Rank 2 | 3 | 8 (gloo) | 10/10 | 58.27 | 15.8 | 31.27 | 4.09 | 9.02 | 11.29 | scaling/cifar_rank-2_w8_gloo_s3 |
| scaling | cifar | Rank 2 | 1 | 8 (nccl) | 10/10 | 60.97 | 15.8 | 26.89 | 4.30 | 9.68 | 6.63 | scaling/cifar_rank-2_w8_nccl_s1 |
| scaling | cifar | SGD | 1 | 16 (gloo) | 10/10 | 41.69 | 1072.7 | 72.10 | 4.35 | 10.02 | 51.85 | scaling/cifar_sgd_w16_gloo_s1 |
| scaling | cifar | SGD | 2 | 16 (gloo) | 10/10 | 41.42 | 1072.7 | 71.50 | 4.16 | 9.32 | 51.87 | scaling/cifar_sgd_w16_gloo_s2 |
| scaling | cifar | SGD | 3 | 16 (gloo) | 10/10 | 46.85 | 1072.7 | 71.63 | 4.37 | 9.79 | 51.18 | scaling/cifar_sgd_w16_gloo_s3 |
| scaling | cifar | SGD | 1 | 16 (nccl) | 10/10 | 52.17 | 1072.7 | 28.57 | 4.32 | 9.69 | 8.85 | scaling/cifar_sgd_w16_nccl_s1 |
| scaling | cifar | SGD | 1 | 1 (gloo) | 10/10 | 81.06 | 0.0 | 19.72 | 4.25 | 9.58 | 0.60 | scaling/cifar_sgd_w1_gloo_s1 |
| scaling | cifar | SGD | 1 | 1 (nccl) | 10/10 | 79.42 | 0.0 | 18.88 | 4.03 | 9.04 | 0.60 | scaling/cifar_sgd_w1_nccl_s1 |
| scaling | cifar | SGD | 1 | 2 (gloo) | 10/10 | 76.55 | 8715.7 | 45.78 | 4.28 | 9.71 | 26.15 | scaling/cifar_sgd_w2_gloo_s1 |
| scaling | cifar | SGD | 1 | 2 (nccl) | 10/10 | 78.19 | 8715.7 | 21.81 | 4.27 | 9.63 | 2.30 | scaling/cifar_sgd_w2_nccl_s1 |
| scaling | cifar | SGD | 1 | 4 (gloo) | 10/10 | 80.20 | 4335.5 | 53.39 | 4.28 | 9.73 | 33.71 | scaling/cifar_sgd_w4_gloo_s1 |
| scaling | cifar | SGD | 1 | 4 (nccl) | 10/10 | 79.65 | 4335.5 | 22.14 | 4.27 | 9.71 | 2.42 | scaling/cifar_sgd_w4_nccl_s1 |
| scaling | cifar | SGD | 1 | 8 (gloo) | 10/10 | 66.20 | 2145.4 | 64.45 | 4.41 | 9.89 | 44.22 | scaling/cifar_sgd_w8_gloo_s1 |
| scaling | cifar | SGD | 2 | 8 (gloo) | 10/10 | 71.06 | 2145.4 | 63.46 | 4.36 | 9.90 | 43.18 | scaling/cifar_sgd_w8_gloo_s2 |
| scaling | cifar | SGD | 3 | 8 (gloo) | 10/10 | 65.99 | 2145.4 | 65.01 | 4.31 | 9.75 | 45.07 | scaling/cifar_sgd_w8_gloo_s3 |
| scaling | cifar | SGD | 1 | 8 (nccl) | 10/10 | 67.57 | 2145.4 | 23.19 | 4.07 | 9.01 | 4.32 | scaling/cifar_sgd_w8_nccl_s1 |

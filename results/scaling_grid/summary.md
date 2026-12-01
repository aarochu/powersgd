## scaling

Speedup = W x (1-worker SGD ms/batch) / (W-worker ms/batch), i.e. epoch time vs 1-GPU SGD.

| Backend | Algorithm | GPUs | ms/batch | forward | backward | reduce | speedup |
|---|---|---|---|---|---|---|---|
| gloo | Rank 2 | 1 | 25.2 | 4.3 | 9.6 | 5.4 | 0.78x |
| gloo | Rank 2 | 2 | 27.1 | 4.3 | 9.6 | 7.1 | 1.46x |
| gloo | Rank 2 | 4 | 28.9 | 4.3 | 9.6 | 8.7 | 2.73x |
| gloo | Rank 2 | 8 | 31.9 | 4.2 | 9.2 | 11.6 | 4.95x |
| gloo | Rank 2 | 16 | 37.6 | 4.3 | 9.5 | 17.3 | 8.40x |
| gloo | SGD | 1 | 19.7 | 4.2 | 9.6 | 0.6 | 1.00x |
| gloo | SGD | 2 | 45.8 | 4.3 | 9.7 | 26.2 | 0.86x |
| gloo | SGD | 4 | 53.4 | 4.3 | 9.7 | 33.7 | 1.48x |
| gloo | SGD | 8 | 64.3 | 4.4 | 9.8 | 44.2 | 2.45x |
| gloo | SGD | 16 | 71.7 | 4.3 | 9.7 | 51.6 | 4.40x |
| nccl | Rank 2 | 1 | 25.3 | 4.3 | 9.6 | 5.5 | 0.75x |
| nccl | Rank 2 | 2 | 26.1 | 4.3 | 9.7 | 5.9 | 1.45x |
| nccl | Rank 2 | 4 | 26.4 | 4.3 | 9.6 | 6.3 | 2.86x |
| nccl | Rank 2 | 8 | 26.9 | 4.3 | 9.7 | 6.6 | 5.62x |
| nccl | Rank 2 | 16 | 29.8 | 4.3 | 9.7 | 9.4 | 10.12x |
| nccl | SGD | 1 | 18.9 | 4.0 | 9.0 | 0.6 | 1.00x |
| nccl | SGD | 2 | 21.8 | 4.3 | 9.6 | 2.3 | 1.73x |
| nccl | SGD | 4 | 22.1 | 4.3 | 9.7 | 2.4 | 3.41x |
| nccl | SGD | 8 | 23.2 | 4.1 | 9.0 | 4.3 | 6.51x |
| nccl | SGD | 16 | 28.6 | 4.3 | 9.7 | 8.8 | 10.58x |


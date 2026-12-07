# minLSTM / minGRU on FI-2010

**Table 1: FI-2010 macro-F1 (%) by prediction horizon k** (higher is better; mean ± std over 1 seed(s))

| Group | Method | k = 10 | k = 20 | k = 50 | k = 100 | Average |
|---|---|---|---|---|---|---|
| Traditional RNNs | GRU | 69.12 | 61.02 | 71.36 | 72.24 | 68.43 |
| Traditional RNNs | LSTM | 68.93 | 59.38 | 70.63 | 71.48 | 67.61 |
| Transformers | Transformer | 67.05 | 59.92 | 72.54 | 72.76 | 68.07 |
| CNN-LSTM (LOB-specific) | DeepLOB | 72.69 | 64.36 | 77.09 | 79.18 | 73.33 |
| Minimal RNNs | minGRU (Ours) | 69.84 | 62.35 | 72.21 | 70.27 | 68.67 |
| Minimal RNNs | minLSTM (Ours) | 69.59 | 60.61 | 71.69 | 70.51 | 68.10 |

**Table 2: FI-2010 Accuracy (%) by prediction horizon k** (higher is better; mean ± std over 1 seed(s))

| Group | Method | k = 10 | k = 20 | k = 50 | k = 100 | Average |
|---|---|---|---|---|---|---|
| Traditional RNNs | GRU | 80.73 | 71.27 | 72.94 | 72.23 | 74.29 |
| Traditional RNNs | LSTM | 80.54 | 68.54 | 72.15 | 71.48 | 73.18 |
| Transformers | Transformer | 79.69 | 70.41 | 74.12 | 72.78 | 74.25 |
| CNN-LSTM (LOB-specific) | DeepLOB | 83.32 | 73.84 | 78.56 | 79.22 | 78.73 |
| Minimal RNNs | minGRU (Ours) | 81.62 | 71.91 | 73.95 | 70.23 | 74.43 |
| Minimal RNNs | minLSTM (Ours) | 81.22 | 71.17 | 73.27 | 70.49 | 74.04 |

**Table 3: Extended FI-2010 results (Accuracy / Precision / Recall / F1, macro, %)**

| k | Method | Params | Acc | Prec | Rec | F1 |
|---|---|---|---|---|---|---|
| 10 | GRU | 235,779 | 80.73 | 73.25 | 66.22 | 69.12 |
| 10 | LSTM | 285,443 | 80.54 | 72.71 | 66.22 | 68.93 |
| 10 | Transformer | 177,411 | 79.69 | 71.07 | 64.28 | 67.05 |
| 10 | DeepLOB | 143,907 | 83.32 | 77.74 | 69.23 | 72.69 |
| 10 | minGRU (Ours) | 120,067 | 81.62 | 75.82 | 66.06 | 69.84 |
| 10 | minLSTM (Ours) | 136,707 | 81.22 | 74.23 | 66.44 | 69.59 |
| 20 | GRU | 235,779 | 71.27 | 64.98 | 58.82 | 61.02 |
| 20 | LSTM | 285,443 | 68.54 | 60.69 | 58.40 | 59.38 |
| 20 | Transformer | 177,411 | 70.41 | 63.22 | 58.01 | 59.92 |
| 20 | DeepLOB | 143,907 | 73.84 | 68.44 | 62.02 | 64.36 |
| 20 | minGRU (Ours) | 120,067 | 71.91 | 65.38 | 60.46 | 62.35 |
| 20 | minLSTM (Ours) | 136,707 | 71.17 | 64.27 | 58.56 | 60.61 |
| 50 | GRU | 235,779 | 72.94 | 71.37 | 71.43 | 71.36 |
| 50 | LSTM | 285,443 | 72.15 | 70.46 | 70.83 | 70.63 |
| 50 | Transformer | 177,411 | 74.12 | 72.65 | 72.45 | 72.54 |
| 50 | DeepLOB | 143,907 | 78.56 | 76.99 | 77.22 | 77.09 |
| 50 | minGRU (Ours) | 120,067 | 73.95 | 72.44 | 72.00 | 72.21 |
| 50 | minLSTM (Ours) | 136,707 | 73.27 | 71.60 | 71.86 | 71.69 |
| 100 | GRU | 235,779 | 72.23 | 72.48 | 72.26 | 72.24 |
| 100 | LSTM | 285,443 | 71.48 | 71.68 | 71.51 | 71.48 |
| 100 | Transformer | 177,411 | 72.78 | 73.01 | 72.77 | 72.76 |
| 100 | DeepLOB | 143,907 | 79.22 | 79.19 | 79.20 | 79.18 |
| 100 | minGRU (Ours) | 120,067 | 70.23 | 71.03 | 70.32 | 70.27 |
| 100 | minLSTM (Ours) | 136,707 | 70.49 | 71.37 | 70.49 | 70.51 |

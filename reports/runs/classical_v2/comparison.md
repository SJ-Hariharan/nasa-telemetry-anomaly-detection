All 81 channels:

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| robust_ewma | 0.274 | 0.168 | 0.208 | 0.064 | 0.017 | 0.692 | 0.033 | 72 | 32 | 4215 | 82.719 | 26.500 | 0.586 | 0.277 |
| sub_pca | 0.305 | 0.530 | 0.387 | 0.173 | 0.108 | 0.760 | 0.189 | 79 | 25 | 653 | 12.815 | 22.000 | 0.708 | 0.439 |
| ar_ridge | 0.287 | 0.571 | 0.382 | 0.203 | 0.141 | 0.846 | 0.241 | 88 | 16 | 537 | 10.539 | 21.000 | 0.709 | 0.490 |
| arx_ridge | 0.290 | 0.598 | 0.391 | 0.210 | 0.084 | 0.875 | 0.153 | 91 | 13 | 998 | 19.586 | 19.000 | 0.704 | 0.490 |

58 calibratable channels (excluding 23 with a constant training signal / degenerate validation scores):

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| robust_ewma | 0.390 | 0.156 | 0.222 | 0.038 | 0.021 | 0.584 | 0.041 | 45 | 32 | 2061 | 55.171 | 32.000 | 0.560 | 0.251 |
| sub_pca | 0.465 | 0.427 | 0.445 | 0.077 | 0.077 | 0.675 | 0.139 | 52 | 25 | 620 | 16.597 | 42.500 | 0.664 | 0.407 |
| ar_ridge | 0.415 | 0.478 | 0.444 | 0.105 | 0.126 | 0.792 | 0.217 | 61 | 16 | 424 | 11.350 | 27.000 | 0.703 | 0.470 |
| arx_ridge | 0.387 | 0.520 | 0.444 | 0.128 | 0.067 | 0.831 | 0.123 | 64 | 13 | 898 | 24.039 | 22.500 | 0.695 | 0.469 |
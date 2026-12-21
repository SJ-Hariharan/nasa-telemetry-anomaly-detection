All 81 channels:

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcn | 0.277 | 0.597 | 0.378 | 0.223 | 0.046 | 0.894 | 0.087 | 93 | 11 | 1935 | 37.974 | 19.000 | 0.684 | 0.444 |

62 calibratable channels (excluding 19 with a constant training signal / degenerate validation scores):

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcn | 0.392 | 0.543 | 0.455 | 0.126 | 0.043 | 0.877 | 0.082 | 71 | 10 | 1584 | 40.183 | 24.000 | 0.667 | 0.426 |
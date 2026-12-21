All 81 channels:

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcn | 0.275 | 0.655 | 0.387 | 0.247 | 0.049 | 0.885 | 0.092 | 92 | 12 | 1803 | 35.384 | 14.500 | 0.685 | 0.455 |

62 calibratable channels (excluding 19 with a constant training signal / degenerate validation scores):

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcn | 0.355 | 0.586 | 0.442 | 0.159 | 0.041 | 0.852 | 0.079 | 69 | 12 | 1605 | 40.716 | 22.000 | 0.662 | 0.439 |
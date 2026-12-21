All 81 channels:

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcn | 0.293 | 0.597 | 0.393 | 0.206 | 0.054 | 0.865 | 0.102 | 90 | 14 | 1577 | 30.949 | 19.500 | 0.697 | 0.452 |

62 calibratable channels (excluding 19 with a constant training signal / degenerate validation scores):

| method | precision | recall | f1 | fpr | event_precision | event_recall | event_f1 | event_tp | event_fn | event_fp | false_alarms_per_10k | median_decision_latency | roc_auc_macro | pr_auc_macro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tcn | 0.422 | 0.525 | 0.468 | 0.107 | 0.047 | 0.840 | 0.089 | 68 | 13 | 1379 | 34.983 | 23.500 | 0.672 | 0.439 |
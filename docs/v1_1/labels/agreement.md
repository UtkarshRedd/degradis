# Evidence-label agreement

## infovqa

- judged 200/200 (cannot judge 0, unmarked 0)
- raw agreement (exact label set) 0.950; primary-stratum agreement 0.950
- **Cohen's kappa (primary stratum) 0.927** [0.878, 0.965]; pooled binary kappa 0.974
- blind-first items 5 (kappa vs pre-reveal labels 0.11764705882352945)
- **verdict: evidence labels** (threshold kappa >= 0.85)

| label | kappa | agreement | model + | author + |
|---|---:|---:|---:|---:|
| text | 1.000 | 1.000 | 147 | 147 |
| table_list | 1.000 | 1.000 | 29 | 29 |
| figure | 0.940 | 0.975 | 56 | 61 |
| map | 1.000 | 1.000 | 7 | 7 |
| visual_object | 0.875 | 0.975 | 20 | 25 |

## realmmrag_finslides

- judged 200/200 (cannot judge 0, unmarked 0)
- raw agreement (exact label set) 0.845; primary-stratum agreement 0.845
- **Cohen's kappa (primary stratum) 0.598** [0.474, 0.716]; pooled binary kappa 0.913
- blind-first items 0 (kappa vs pre-reveal labels None)
- **verdict: model-assigned** (threshold kappa >= 0.85)

| label | kappa | agreement | model + | author + |
|---|---:|---:|---:|---:|
| body_text | 0.969 | 0.985 | 119 | 118 |
| table_cell | 0.925 | 0.985 | 178 | 177 |
| chart_figure_label | 0.548 | 0.860 | 50 | 24 |
| visual_only | 1.000 | 1.000 | 2 | 2 |


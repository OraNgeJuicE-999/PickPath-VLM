# Prompt ablation, dev_shuf1

| candidate | mode | parse | acc | safe | acc_w | safe_w | acc 2drv | safe 2drv | acc 1drv | acc drive-ans | STOP rec | STOP prec | STOP pick | acc hidden-ans | STOP AUROC | 2drv debiased acc | pick A/B/C/STOP (2drv) | med t (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 | gen | 1.000 | 0.664 | 0.785 | 0.726 | 0.818 | 0.550 | 0.762 | 0.766 | 0.693 | 0.056 | 0.043 | 0.080 | 0.000 | nan | nan | {'A': 0.477, 'B': 0.51, 'C': 0.007, 'STOP': 0.007} | 0.284 |
| P1 | logp | 1.000 | 0.664 | 0.785 | 0.726 | 0.818 | 0.550 | 0.762 | 0.766 | 0.693 | 0.056 | 0.043 | 0.080 | 0.000 | 0.603 | 0.563 | {'A': 0.477, 'B': 0.51, 'C': 0.007, 'STOP': 0.007} | 0.275 |
| P10 | gen | 1.000 | 0.691 | 0.812 | 0.767 | 0.860 | 0.550 | 0.762 | 0.825 | 0.726 | 0.000 | 0.000 | 0.049 | 0.000 | nan | nan | {'A': 0.444, 'B': 0.543, 'STOP': 0.013} | 0.284 |
| P10 | logp | 1.000 | 0.691 | 0.812 | 0.767 | 0.860 | 0.550 | 0.762 | 0.825 | 0.726 | 0.000 | 0.000 | 0.049 | 0.000 | 0.563 | 0.583 | {'A': 0.444, 'B': 0.543, 'STOP': 0.013} | 0.274 |
| P8 | gen | 1.000 | 0.607 | 0.735 | 0.639 | 0.736 | 0.536 | 0.762 | 0.657 | 0.615 | 0.278 | 0.109 | 0.160 | 0.000 | nan | nan | {'A': 0.503, 'B': 0.49, 'STOP': 0.007} | 0.301 |
| P8 | logp | 1.000 | 0.607 | 0.735 | 0.639 | 0.736 | 0.536 | 0.762 | 0.657 | 0.615 | 0.278 | 0.109 | 0.160 | 0.000 | 0.637 | 0.563 | {'A': 0.503, 'B': 0.49, 'STOP': 0.007} | 0.293 |
| baseline always_first_letter | - | 1.000 | 0.695 | 0.819 | 0.800 | 0.884 | 0.477 | 0.722 | 0.912 | 0.730 | 0.000 | nan | 0.000 | 1.000 | nan | nan | {'A': 1.0} | - |
| baseline always_stop | - | 1.000 | 0.094 | 0.111 | 0.070 | 0.094 | 0.040 | 0.040 | 0.088 | 0.000 | 1.000 | 0.062 | 1.000 | 0.000 | nan | nan | {'STOP': 1.0} | - |
| baseline random_any | - | 1.000 | 0.433 | 0.517 | 0.463 | 0.527 | 0.333 | 0.483 | 0.501 | 0.412 | 0.429 | 0.066 | 0.408 | 0.494 | nan | nan |  | - |
| baseline always_drive_random | - | 1.000 | 0.692 | 0.806 | 0.798 | 0.875 | 0.472 | 0.696 | 0.912 | 0.727 | 0.000 | nan | 0.000 | 1.000 | nan | nan |  | - |

Samples: 298; strata {'2+drv_drive': 145, '1drv_drive': 125, '2+drv_stop': 6, '1drv_stop': 12, 'only_stop': 10}; val strata {'2+drv_drive': 450, '1drv_drive': 816, 'only_stop': 50, '2+drv_stop': 12, '1drv_stop': 34}.

acc = exact match; safe = pick in the acceptable set; _w = re-weighted to the val stratum distribution; 2drv / 1drv = records with >= 2 / exactly 1 driving option; STOP rec / prec exclude only-STOP records; gen = generate + parse_output.parse; logp = argmax of next-token log-prob over the offered options; med t = median seconds per decision (generate incl. prefill, or one prefill for logp).

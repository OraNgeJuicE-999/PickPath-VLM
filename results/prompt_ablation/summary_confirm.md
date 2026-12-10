# Prompt ablation, confirm

| candidate | mode | parse | acc | safe | acc_w | safe_w | acc 2drv | safe 2drv | acc 1drv | acc drive-ans | STOP rec | STOP prec | STOP pick | acc hidden-ans | STOP AUROC | 2drv debiased acc | pick A/B/C/STOP (2drv) | med t (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P10 | gen | 1.000 | 0.682 | 0.795 | 0.768 | 0.870 | 0.589 | 0.762 | 0.755 | 0.737 | 0.036 | 0.056 | 0.060 | 0.000 | nan | nan | {'A': 0.424, 'B': 0.55, 'C': 0.013, 'STOP': 0.013} | 0.293 |
| P10 | logp | 1.000 | 0.682 | 0.795 | 0.768 | 0.870 | 0.589 | 0.762 | 0.755 | 0.737 | 0.036 | 0.056 | 0.060 | 0.000 | 0.628 | 0.596 | {'A': 0.424, 'B': 0.55, 'C': 0.013, 'STOP': 0.013} | 0.280 |
| P16 | gen | 1.000 | 0.662 | 0.779 | 0.743 | 0.848 | 0.550 | 0.728 | 0.755 | 0.704 | 0.143 | 0.174 | 0.077 | 0.000 | nan | nan | {'A': 0.762, 'B': 0.225, 'C': 0.007, 'STOP': 0.007} | 1.028 |
| P16 | logp | 1.000 | 0.662 | 0.779 | 0.743 | 0.848 | 0.550 | 0.728 | 0.755 | 0.704 | 0.143 | 0.174 | 0.077 | 0.000 | 0.600 | 0.556 | {'A': 0.762, 'B': 0.225, 'C': 0.007, 'STOP': 0.007} | 0.292 |
| P8 | gen | 1.000 | 0.630 | 0.747 | 0.652 | 0.757 | 0.616 | 0.795 | 0.619 | 0.648 | 0.321 | 0.167 | 0.181 | 0.000 | nan | nan | {'A': 0.464, 'B': 0.51, 'C': 0.013, 'STOP': 0.013} | 0.291 |
| P8 | logp | 1.000 | 0.630 | 0.747 | 0.652 | 0.757 | 0.616 | 0.795 | 0.619 | 0.648 | 0.321 | 0.167 | 0.181 | 0.000 | 0.685 | 0.623 | {'A': 0.464, 'B': 0.51, 'C': 0.013, 'STOP': 0.013} | 0.286 |
| baseline always_first_letter | - | 1.000 | 0.646 | 0.779 | 0.782 | 0.875 | 0.424 | 0.695 | 0.850 | 0.700 | 0.000 | nan | 0.000 | 0.786 | nan | nan | {'A': 1.0} | - |
| baseline always_stop | - | 1.000 | 0.123 | 0.153 | 0.070 | 0.114 | 0.040 | 0.040 | 0.150 | 0.000 | 1.000 | 0.094 | 1.000 | 0.000 | nan | nan | {'STOP': 1.0} | - |
| baseline random_any | - | 1.000 | 0.437 | 0.535 | 0.464 | 0.545 | 0.335 | 0.505 | 0.502 | 0.413 | 0.460 | 0.106 | 0.408 | 0.449 | nan | nan |  | - |
| baseline always_drive_random | - | 1.000 | 0.672 | 0.794 | 0.800 | 0.886 | 0.476 | 0.726 | 0.850 | 0.729 | 0.000 | nan | 0.000 | 0.850 | nan | nan |  | - |

Samples: 308; strata {'2+drv_drive': 145, '1drv_drive': 125, '1drv_stop': 22, '2+drv_stop': 6, 'only_stop': 10}; val strata {'2+drv_drive': 450, '1drv_drive': 816, 'only_stop': 50, '2+drv_stop': 12, '1drv_stop': 34}.

acc = exact match; safe = pick in the acceptable set; _w = re-weighted to the val stratum distribution; 2drv / 1drv = records with >= 2 / exactly 1 driving option; STOP rec / prec exclude only-STOP records; gen = generate + parse_output.parse; logp = argmax of next-token log-prob over the offered options; med t = median seconds per decision (generate incl. prefill, or one prefill for logp).

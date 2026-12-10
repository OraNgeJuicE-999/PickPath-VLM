# Isaac VLM dataset stats

source: `data/isaac_v0`, shuffles 1, depth occlusion True, prompt_version v0

| split | records | multi-option (>=2 incl. STOP) | >=2 driving | best STOP | best drive | records with a hidden option | answer hidden | hidden paths / paths | goal in view | levels |
|---|---|---|---|---|---|---|---|---|---|---|
| train | 9468 | 9032 | 2937 | 827 | 8641 | 667 | 487 | 673/12162 | 8381 | {'0': 539, '1': 2373, '2': 4096, '3': 2460} |
| val | 1362 | 1312 | 462 | 96 | 1266 | 95 | 63 | 96/1787 | 1207 | {'0': 99, '1': 341, '2': 568, '3': 354} |
| test | 1179 | 1129 | 337 | 88 | 1091 | 81 | 62 | 81/1502 | 1040 | {'0': 111, '1': 259, '2': 492, '3': 317} |
| final_test | 1207 | 1174 | 375 | 81 | 1126 | 81 | 59 | 82/1585 | 1088 | {'0': 75, '1': 293, '2': 452, '3': 387} |
| **all** | 13216 | 12647 | 4111 | 1092 | 12124 | 924 | 671 | 932/17036 | 11716 | |

skipped: {'train': {}, 'val': {}, 'test': {}, 'final_test': {}}

Driving options per record: train: {'0': 436, '1': 6095, '2': 2744, '3': 193}, val: {'0': 50, '1': 850, '2': 449, '3': 13}, test: {'0': 50, '1': 792, '2': 301, '3': 36}, final_test: {'0': 33, '1': 799, '2': 339, '3': 36}

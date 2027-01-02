# Galaxy10 test results

2651 galaxies. Mean across 3 seeds. Disagreement refers to raw views.

| Training | Views | Accuracy | Macro F1 | NLL | Disagreement |
|---|---:|---:|---:|---:|---:|
| plain | 1 | 0.7371 | 0.7082 | 1.0017 | 0.0000 |
| plain | 4 | 0.7695 | 0.7318 | 0.7549 | 0.4012 |
| plain | 8 | 0.7747 | 0.7369 | 0.7135 | 0.5065 |
| augmented | 1 | 0.7719 | 0.7419 | 0.6878 | 0.0000 |
| augmented | 4 | 0.7870 | 0.7583 | 0.6414 | 0.2238 |
| augmented | 8 | 0.7898 | 0.7614 | 0.6365 | 0.2835 |
| resnet18 | 1 | 0.8066 | 0.7873 | 0.7025 | 0.0000 |
| resnet18 | 4 | 0.8292 | 0.8124 | 0.5488 | 0.2477 |
| resnet18 | 8 | 0.8333 | 0.8156 | 0.5258 | 0.3174 |

**primary_D4_vs_original**: +1.79 pp. Paired 95% CI +1.21 to +2.38 pp.

**secondary_training_augmentation**: +3.48 pp. Paired 95% CI +2.50 to +4.51 pp.

## Exploratory error counts after D4 averaging

| Model | Unstable (errors / total) | Stable (errors / total) |
|---|---:|---:|
| plain_17 | 535/1386 | 66/1265 |
| plain_42 | 528/1392 | 81/1259 |
| plain_91 | 492/1250 | 90/1401 |
| augmented_17 | 351/728 | 201/1923 |
| augmented_42 | 384/800 | 174/1851 |
| augmented_91 | 338/727 | 224/1924 |
| resnet18_17 | 336/874 | 120/1777 |
| resnet18_42 | 312/801 | 124/1850 |
| resnet18_91 | 313/849 | 121/1802 |

Intervals condition on the trained checkpoints and class counts. The evaluation is internal to Galaxy10 DECaLS.
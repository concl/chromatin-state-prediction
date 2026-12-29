# Distillation Theory 2×2 Matrix Report: `IHECRE00000001`

## 1. 2×2 Distillation Matrix

| Cell | Model & Pipeline | Backbone Capacity | Pipeline | Overall Acc | Balanced Acc | Macro F1 | Weighted F1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** | Custom Enformer (251.3M) + Our Pipeline | 251.3M (11T) | Our Pipeline | 0.4499 | 0.4830 | 0.2858 | 0.4691 |
| **C2** | Genentech Pruned (71.4M) + Our Pipeline | 71.4M (1T) | Our Pipeline | 0.3177 | 0.3486 | 0.1747 | 0.3324 |
| **C3** | Custom Enformer (251.3M) + Genentech gReLU Pipeline | 251.3M (11T) | Genentech gReLU | PENDING | PENDING | PENDING | PENDING |
| **C4** | Genentech Pruned (71.4M) + Genentech gReLU Pipeline | 71.4M (1T) | Genentech gReLU | 0.2455 | 0.2634 | 0.1291 | 0.2729 |

> Note: Legacy eval log (evaluate_20260907_081627.log) reports Overall Acc=0.4498, Balanced Acc=0.4832; JSON (custom_metrics.json) adds Macro F1=0.2858.

## 2. Factor Decomposition (Size/Distillation vs. Training Pipeline)

| Metric | Size (Genentech: C3-C4) | Size (Ours: C1-C2) | Pipeline (251.3M: C1-C3) | Pipeline (71.4M: C2-C4) | Total Gap (C1-C4) | % Size (C3-C4) | % Pipeline (C1-C3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall Accuracy | N/A | +0.1322 | N/A | +0.0723 | +0.2045 | N/A | N/A |
| Balanced Accuracy | N/A | +0.1344 | N/A | +0.0852 | +0.2196 | N/A | N/A |
| Macro F1 | N/A | +0.1111 | N/A | +0.0455 | +0.1567 | N/A | N/A |
| Weighted F1 | N/A | +0.1367 | N/A | +0.0595 | +0.1962 | N/A | N/A |

## 3. Per-Class Accuracy & F1 (`1_TssA` through `18_Quies`)

| State | Support | C1 (251.3M, Ours) | C2 (71.4M, Ours) | C3 (251.3M, Genentech) | C4 (71.4M, Genentech) | dAcc Size (C1-C2) | dAcc Pipe (C2-C4) | dAcc Size (C3-C4) | dAcc Pipe (C1-C3) | dAcc Total (C1-C4) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_TssA` | 5128 | 0.7009 | 0.6751 | PENDING | 0.6221 | +0.0257 | +0.0530 | N/A | N/A | +0.0788 |
| `2_TssFlnk` | 11821 | 0.3727 | 0.2488 | PENDING | 0.2058 | +0.1239 | +0.0430 | N/A | N/A | +0.1669 |
| `3_TssFlnkU` | 201 | 0.4030 | 0.5274 | PENDING | 0.4279 | -0.1244 | +0.0995 | N/A | N/A | -0.0249 |
| `4_TssFlnkD` | 2756 | 0.4575 | 0.2322 | PENDING | 0.2250 | +0.2253 | +0.0073 | N/A | N/A | +0.2326 |
| `5_Tx` | 105831 | 0.7779 | 0.3010 | PENDING | 0.1095 | +0.4768 | +0.1916 | N/A | N/A | +0.6684 |
| `6_TxWk` | 197663 | 0.4318 | 0.1052 | PENDING | 0.1416 | +0.3266 | -0.0364 | N/A | N/A | +0.2902 |
| `7_EnhG1` | 7620 | 0.5248 | 0.1756 | PENDING | 0.0963 | +0.3492 | +0.0793 | N/A | N/A | +0.4285 |
| `8_EnhG2` | 171 | 0.6316 | 0.3743 | PENDING | 0.0819 | +0.2573 | +0.2924 | N/A | N/A | +0.5497 |
| `9_EnhA1` | 1518 | 0.6390 | 0.3228 | PENDING | 0.1344 | +0.3162 | +0.1884 | N/A | N/A | +0.5046 |
| `10_EnhA2` | 1310 | 0.2435 | 0.1901 | PENDING | 0.1069 | +0.0534 | +0.0832 | N/A | N/A | +0.1366 |
| `11_EnhWk` | 53298 | 0.4859 | 0.3442 | PENDING | 0.3346 | +0.1418 | +0.0095 | N/A | N/A | +0.1513 |
| `12_ZNF/Rpts` | 52547 | 0.2336 | 0.1877 | PENDING | 0.1531 | +0.0459 | +0.0346 | N/A | N/A | +0.0805 |
| `13_Het` | 115116 | 0.3316 | 0.1974 | PENDING | 0.1495 | +0.1343 | +0.0479 | N/A | N/A | +0.1822 |
| `14_TssBiv` | 651 | 0.6743 | 0.7312 | PENDING | 0.7204 | -0.0568 | +0.0108 | N/A | N/A | -0.0461 |
| `15_EnhBiv` | 645 | 0.4450 | 0.5101 | PENDING | 0.3256 | -0.0651 | +0.1845 | N/A | N/A | +0.1194 |
| `16_ReprPC` | 45520 | 0.4995 | 0.4750 | PENDING | 0.3582 | +0.0244 | +0.1168 | N/A | N/A | +0.1413 |
| `17_ReprPCWk` | 473597 | 0.3062 | 0.1650 | PENDING | 0.2329 | +0.1412 | -0.0679 | N/A | N/A | +0.0733 |
| `18_Quies` | 660159 | 0.5357 | 0.5120 | PENDING | 0.3160 | +0.0237 | +0.1960 | N/A | N/A | +0.2197 |

# Transformer Theory 4-Way Comparison (`IHECRE00000001`)

| # | Model | Transformer Layers | Params (Total / Active-Backbone) | Source |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **Custom Enformer (11T)** | 11 | 251.3M / 229.9M | `/u/home/a/aparikh/enformer/playground/genentech/auroc_ap_IHECRE00000001/custom_metrics.json` |
| 2 | **Custom Conv-Only (0T)** | 0 | 77.0M / 55.7M | `/u/home/a/aparikh/enformer/playground/ablation_no_transformer/IHECRE00000001/results/metrics.json` |
| 3 | **Genentech gReLU (1T Baseline)** | 1 | 71.5M / 71.4M | `/u/home/a/aparikh/enformer/playground/genentech/results_IHECRE00000001/metrics.json` |
| 4 | **Genentech gReLU (11T Expanded)** | 11 | 229.9M / 229.8M | `/u/home/a/aparikh/enformer/genentech_11tx_ablation/results_IHECRE00000001` |

> Custom 11T legacy eval log (evaluate_20260907_081627.log) reports Overall Acc=0.4498, Balanced Acc=0.4832; custom_metrics.json provides full Macro-F1=0.2858.

## Overall Metrics

| Metric | Custom (11T) | Custom (0T) | Genentech (1T) | Genentech (11T) | d(Gen11T - Gen1T) | Gap Recovered |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall Accuracy | 0.4499 | 0.2966 | 0.2455 | PENDING | N/A | N/A |
| Balanced Accuracy | 0.4830 | 0.2200 | 0.2634 | PENDING | N/A | N/A |
| Macro Recall | 0.4830 | 0.2200 | 0.2634 | PENDING | N/A | N/A |
| Macro-F1 | 0.2858 | 0.1188 | 0.1291 | PENDING | N/A | N/A |
| Weighted-F1 | 0.4691 | 0.2804 | 0.2729 | PENDING | N/A | N/A |

## Per-Class Accuracy & F1 (`1_TssA` through `18_Quies`)

| State | Regime | Support | C11T Acc | C0T Acc | G1T Acc | G11T Acc | d(G11-G1) | Gap Recov | C11T F1 | G1T F1 | G11T F1 |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_TssA`** | Localized | 5,128 | 0.7009 | 0.4626 | 0.6221 | PENDING | N/A | N/A | 0.6255 | 0.3938 | PENDING |
| `2_TssFlnk` | Localized | 11,821 | 0.3727 | 0.2206 | 0.2058 | PENDING | N/A | N/A | 0.4373 | 0.1764 | PENDING |
| `3_TssFlnkU` | Localized | 201 | 0.4030 | 0.2637 | 0.4279 | PENDING | N/A | N/A | 0.0402 | 0.0075 | PENDING |
| `4_TssFlnkD` | Localized | 2,756 | 0.4575 | 0.0671 | 0.2250 | PENDING | N/A | N/A | 0.1773 | 0.0410 | PENDING |
| **`5_Tx`** | Broad/Distal | 105,831 | 0.7779 | 0.0236 | 0.1095 | PENDING | N/A | N/A | 0.6305 | 0.1280 | PENDING |
| `6_TxWk` | Broad/Distal | 197,663 | 0.4318 | 0.0359 | 0.1416 | PENDING | N/A | N/A | 0.4345 | 0.1584 | PENDING |
| `7_EnhG1` | Broad/Distal | 7,620 | 0.5248 | 0.0056 | 0.0963 | PENDING | N/A | N/A | 0.2223 | 0.0337 | PENDING |
| `8_EnhG2` | Broad/Distal | 171 | 0.6316 | 0.0643 | 0.0819 | PENDING | N/A | N/A | 0.0599 | 0.0031 | PENDING |
| **`9_EnhA1`** | Localized | 1,518 | 0.6390 | 0.0290 | 0.1344 | PENDING | N/A | N/A | 0.1311 | 0.0294 | PENDING |
| `10_EnhA2` | Localized | 1,310 | 0.2435 | 0.1130 | 0.1069 | PENDING | N/A | N/A | 0.1186 | 0.0174 | PENDING |
| `11_EnhWk` | Broad/Distal | 53,298 | 0.4859 | 0.2148 | 0.3346 | PENDING | N/A | N/A | 0.3620 | 0.2106 | PENDING |
| **`12_ZNF/Rpts`** | Broad/Distal | 52,547 | 0.2336 | 0.1206 | 0.1531 | PENDING | N/A | N/A | 0.2803 | 0.1473 | PENDING |
| **`13_Het`** | Broad/Distal | 115,116 | 0.3316 | 0.0610 | 0.1495 | PENDING | N/A | N/A | 0.2661 | 0.1295 | PENDING |
| `14_TssBiv` | Localized | 651 | 0.6743 | 0.7204 | 0.7204 | PENDING | N/A | N/A | 0.1154 | 0.0435 | PENDING |
| `15_EnhBiv` | Localized | 645 | 0.4450 | 0.4016 | 0.3256 | PENDING | N/A | N/A | 0.0095 | 0.0068 | PENDING |
| **`16_ReprPC`** | Broad/Distal | 45,520 | 0.4995 | 0.4206 | 0.3582 | PENDING | N/A | N/A | 0.2541 | 0.1417 | PENDING |
| **`17_ReprPCWk`** | Broad/Distal | 473,597 | 0.3062 | 0.1614 | 0.2329 | PENDING | N/A | N/A | 0.3886 | 0.2641 | PENDING |
| `18_Quies` | Broad/Distal | 660,159 | 0.5357 | 0.5736 | 0.3160 | PENDING | N/A | N/A | 0.5912 | 0.3921 | PENDING |

## Broad/Distal Domain Recovery Summary

| Functional Regime Group | C11T Mean Acc | C0T Mean Acc | G1T Mean Acc | G11T Mean Acc | d(G11-G1) | Gap Recov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Localized Motif / Core Regulatory (8 states) | 0.4920 | 0.2847 | 0.3460 | PENDING | N/A | N/A |
| Spotlight Localized (1_TssA, 9_EnhA1) | 0.6699 | 0.2458 | 0.3782 | PENDING | N/A | N/A |
| Broad / Distal Chromatin Domains (10 states) | 0.4759 | 0.1681 | 0.1974 | PENDING | N/A | N/A |
| Spotlight Broad/Distal (5_Tx, 12_ZNF/Rpts, 13_Het, 16_ReprPC, 17_ReprPCWk) | 0.4298 | 0.1574 | 0.2006 | PENDING | N/A | N/A |

# Transformer Theory 4-Way Comparison (`IHECRE00000001`)

| # | Model | Transformer Layers | Params (Total / Active-Backbone) | Source |
| :---: | :--- | :---: | :---: | :--- |
| 1 | **Custom Enformer (11T)** | 11 | 251.3M / 229.9M | `/u/home/a/aparikh/enformer/playground/genentech/auroc_ap_IHECRE00000001/custom_metrics.json` |
| 2 | **Custom Conv-Only (0T)** | 0 | 77.0M / 55.7M | `/u/home/a/aparikh/enformer/playground/ablation_no_transformer/IHECRE00000001/results/metrics.json` |
| 3 | **Genentech gReLU (1T Baseline)** | 1 | 71.5M / 71.4M | `/u/home/a/aparikh/enformer/playground/genentech/results_IHECRE00000001/metrics.json` |
| 4 | **Genentech gReLU (11T Expanded)** | 11 | 229.9M / 229.8M | `/u/home/a/aparikh/enformer/genentech_11tx_ablation/results_IHECRE00000001/metrics.json` |

> Custom 11T legacy eval log (evaluate_20260907_081627.log) reports Overall Acc=0.4498, Balanced Acc=0.4832; custom_metrics.json provides full Macro-F1=0.2858.

## Overall Metrics

| Metric | Custom (11T) | Custom (0T) | Genentech (1T) | Genentech (11T) | d(Gen11T - Gen1T) | Gap Recovered |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Overall Accuracy | 0.4499 | 0.2966 | 0.2455 | 0.2638 | +0.0183 | +9.0% |
| Balanced Accuracy | 0.4830 | 0.2200 | 0.2634 | 0.3629 | +0.0995 | +45.3% |
| Macro Recall | 0.4830 | 0.2200 | 0.2634 | 0.3629 | +0.0995 | +45.3% |
| Macro-F1 | 0.2858 | 0.1188 | 0.1291 | 0.1784 | +0.0492 | +31.4% |
| Weighted-F1 | 0.4691 | 0.2804 | 0.2729 | 0.2821 | +0.0092 | +4.7% |

## Per-Class Accuracy & F1 (`1_TssA` through `18_Quies`)

| State | Regime | Support | C11T Acc | C0T Acc | G1T Acc | G11T Acc | d(G11-G1) | Gap Recov | C11T F1 | G1T F1 | G11T F1 |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_TssA`** | Localized | 5,128 | 0.7009 | 0.4626 | 0.6221 | 0.6492 | +0.0271 | +34.4% | 0.6255 | 0.3938 | 0.5204 |
| `2_TssFlnk` | Localized | 11,821 | 0.3727 | 0.2206 | 0.2058 | 0.3521 | +0.1463 | +87.6% | 0.4373 | 0.1764 | 0.3432 |
| `3_TssFlnkU` | Localized | 201 | 0.4030 | 0.2637 | 0.4279 | 0.5622 | +0.1343 | -540.0% | 0.0402 | 0.0075 | 0.0177 |
| `4_TssFlnkD` | Localized | 2,756 | 0.4575 | 0.0671 | 0.2250 | 0.2242 | -0.0007 | -0.3% | 0.1773 | 0.0410 | 0.0690 |
| **`5_Tx`** | Broad/Distal | 105,831 | 0.7779 | 0.0236 | 0.1095 | 0.2446 | +0.1352 | +20.2% | 0.6305 | 0.1280 | 0.2734 |
| `6_TxWk` | Broad/Distal | 197,663 | 0.4318 | 0.0359 | 0.1416 | 0.2993 | +0.1577 | +54.3% | 0.4345 | 0.1584 | 0.2408 |
| `7_EnhG1` | Broad/Distal | 7,620 | 0.5248 | 0.0056 | 0.0963 | 0.0828 | -0.0135 | -3.2% | 0.2223 | 0.0337 | 0.0687 |
| `8_EnhG2` | Broad/Distal | 171 | 0.6316 | 0.0643 | 0.0819 | 0.4503 | +0.3684 | +67.0% | 0.0599 | 0.0031 | 0.0097 |
| **`9_EnhA1`** | Localized | 1,518 | 0.6390 | 0.0290 | 0.1344 | 0.4750 | +0.3406 | +67.5% | 0.1311 | 0.0294 | 0.0764 |
| `10_EnhA2` | Localized | 1,310 | 0.2435 | 0.1130 | 0.1069 | 0.2275 | +0.1206 | +88.3% | 0.1186 | 0.0174 | 0.0624 |
| `11_EnhWk` | Broad/Distal | 53,298 | 0.4859 | 0.2148 | 0.3346 | 0.4083 | +0.0736 | +48.7% | 0.3620 | 0.2106 | 0.2510 |
| **`12_ZNF/Rpts`** | Broad/Distal | 52,547 | 0.2336 | 0.1206 | 0.1531 | 0.2172 | +0.0641 | +79.7% | 0.2803 | 0.1473 | 0.1991 |
| **`13_Het`** | Broad/Distal | 115,116 | 0.3316 | 0.0610 | 0.1495 | 0.1732 | +0.0238 | +13.0% | 0.2661 | 0.1295 | 0.1886 |
| `14_TssBiv` | Localized | 651 | 0.6743 | 0.7204 | 0.7204 | 0.6974 | -0.0230 | +50.0% | 0.1154 | 0.0435 | 0.0857 |
| `15_EnhBiv` | Localized | 645 | 0.4450 | 0.4016 | 0.3256 | 0.4527 | +0.1271 | +106.5% | 0.0095 | 0.0068 | 0.0091 |
| **`16_ReprPC`** | Broad/Distal | 45,520 | 0.4995 | 0.4206 | 0.3582 | 0.4865 | +0.1283 | +90.9% | 0.2541 | 0.1417 | 0.1668 |
| **`17_ReprPCWk`** | Broad/Distal | 473,597 | 0.3062 | 0.1614 | 0.2329 | 0.3358 | +0.1029 | +140.4% | 0.3886 | 0.2641 | 0.3362 |
| `18_Quies` | Broad/Distal | 660,159 | 0.5357 | 0.5736 | 0.3160 | 0.1935 | -0.1225 | -55.8% | 0.5912 | 0.3921 | 0.2925 |

## Broad/Distal Domain Recovery Summary

| Functional Regime Group | C11T Mean Acc | C0T Mean Acc | G1T Mean Acc | G11T Mean Acc | d(G11-G1) | Gap Recov |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Localized Motif / Core Regulatory (8 states) | 0.4920 | 0.2847 | 0.3460 | 0.4550 | +0.1090 | +74.7% |
| Spotlight Localized (1_TssA, 9_EnhA1) | 0.6699 | 0.2458 | 0.3782 | 0.5621 | +0.1838 | +63.0% |
| Broad / Distal Chromatin Domains (10 states) | 0.4759 | 0.1681 | 0.1974 | 0.2892 | +0.0918 | +33.0% |
| Spotlight Broad/Distal (5_Tx, 12_ZNF/Rpts, 13_Het, 16_ReprPC, 17_ReprPCWk) | 0.4298 | 0.1574 | 0.2006 | 0.2915 | +0.0909 | +39.7% |

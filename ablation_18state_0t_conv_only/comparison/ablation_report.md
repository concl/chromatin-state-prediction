# Transformer Depth Ablation Report: `IHECRE00000001`

## Model Configurations

| Model | Transformer Layers | Active / Backbone Params | Total Params | Source |
| :--- | :---: | :---: | :---: | :--- |
| **Full Custom Enformer** | 11 | 229.9M | 251.3M | `/u/home/a/aparikh/enformer/playground/genentech/auroc_ap_IHECRE00000001/custom_metrics.json` |
| **Genentech Pruned Enformer** | 1 | 71.4M | 71.5M | `/u/home/a/aparikh/enformer/playground/genentech/results_IHECRE00000001/metrics.json` |
| **Conv-Only Ablated Enformer** | 0 | 55.7M | 77.0M | `/u/home/a/aparikh/enformer/playground/ablation_no_transformer/IHECRE00000001/results/metrics.json` |

> Note: Baseline log (evaluate_20260907_081627.log) reports Overall Acc=0.4498, Balanced Acc=0.4832; JSON (custom_metrics.json) also includes Macro-F1=0.2858, AUROC, and AP.

## Overall Metrics

| Metric | Custom (11T) | Genentech (1T) | Conv-Only (0T) | Delta (0T - 11T) | Delta (0T - 1T) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Overall Accuracy | 0.4499 | 0.2455 | 0.2966 | -0.1533 | +0.0512 |
| Balanced Accuracy | 0.4830 | 0.2634 | 0.2200 | -0.2631 | -0.0435 |
| Macro Recall | 0.4830 | 0.2634 | 0.2200 | -0.2631 | -0.0435 |
| Macro-F1 | 0.2858 | 0.1291 | 0.1188 | -0.1670 | -0.0103 |
| Weighted-F1 | 0.4691 | 0.2729 | 0.2804 | -0.1888 | +0.0074 |
| Macro-AUROC | 0.8973 | N/A | N/A | N/A | N/A |
| Macro-AP | 0.2858 | N/A | N/A | N/A | N/A |

## Per-Class Breakdown (`1_TssA` through `18_Quies`)

| State | Regime | Support | 11T Recall | 1T Recall | 0T Recall | dRec (0T-11T) | 11T F1 | 1T F1 | 0T F1 | dF1 (0T-11T) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_TssA` | Localized | 5,128 | 0.7009 | 0.6221 | 0.4626 | -0.2383 | 0.6255 | 0.3938 | 0.3909 | -0.2346 |
| `2_TssFlnk` | Localized | 11,821 | 0.3727 | 0.2058 | 0.2206 | -0.1521 | 0.4373 | 0.1764 | 0.2498 | -0.1875 |
| `3_TssFlnkU` | Localized | 201 | 0.4030 | 0.4279 | 0.2637 | -0.1393 | 0.0402 | 0.0075 | 0.0029 | -0.0373 |
| `4_TssFlnkD` | Localized | 2,756 | 0.4575 | 0.2250 | 0.0671 | -0.3904 | 0.1773 | 0.0410 | 0.0311 | -0.1462 |
| `5_Tx` | Broad/Distal | 105,831 | 0.7779 | 0.1095 | 0.0236 | -0.7542 | 0.6305 | 0.1280 | 0.0411 | -0.5894 |
| `6_TxWk` | Broad/Distal | 197,663 | 0.4318 | 0.1416 | 0.0359 | -0.3959 | 0.4345 | 0.1584 | 0.0585 | -0.3759 |
| `7_EnhG1` | Broad/Distal | 7,620 | 0.5248 | 0.0963 | 0.0056 | -0.5192 | 0.2223 | 0.0337 | 0.0067 | -0.2156 |
| `8_EnhG2` | Broad/Distal | 171 | 0.6316 | 0.0819 | 0.0643 | -0.5673 | 0.0599 | 0.0031 | 0.0045 | -0.0554 |
| `9_EnhA1` | Localized | 1,518 | 0.6390 | 0.1344 | 0.0290 | -0.6100 | 0.1311 | 0.0294 | 0.0125 | -0.1186 |
| `10_EnhA2` | Localized | 1,310 | 0.2435 | 0.1069 | 0.1130 | -0.1305 | 0.1186 | 0.0174 | 0.0310 | -0.0876 |
| `11_EnhWk` | Broad/Distal | 53,298 | 0.4859 | 0.3346 | 0.2148 | -0.2711 | 0.3620 | 0.2106 | 0.1692 | -0.1928 |
| `12_ZNF/Rpts` | Broad/Distal | 52,547 | 0.2336 | 0.1531 | 0.1206 | -0.1130 | 0.2803 | 0.1473 | 0.1425 | -0.1378 |
| `13_Het` | Broad/Distal | 115,116 | 0.3316 | 0.1495 | 0.0610 | -0.2706 | 0.2661 | 0.1295 | 0.0831 | -0.1830 |
| `14_TssBiv` | Localized | 651 | 0.6743 | 0.7204 | 0.7204 | +0.0461 | 0.1154 | 0.0435 | 0.0558 | -0.0596 |
| `15_EnhBiv` | Localized | 645 | 0.4450 | 0.3256 | 0.4016 | -0.0434 | 0.0095 | 0.0068 | 0.0068 | -0.0026 |
| `16_ReprPC` | Broad/Distal | 45,520 | 0.4995 | 0.3582 | 0.4206 | -0.0788 | 0.2541 | 0.1417 | 0.1375 | -0.1166 |
| `17_ReprPCWk` | Broad/Distal | 473,597 | 0.3062 | 0.2329 | 0.1614 | -0.1449 | 0.3886 | 0.2641 | 0.2090 | -0.1796 |
| `18_Quies` | Broad/Distal | 660,159 | 0.5357 | 0.3160 | 0.5736 | +0.0379 | 0.5912 | 0.3921 | 0.5062 | -0.0850 |

## Localized Motif States vs Broad/Distal Domain States

| Functional Regime Group | 11T Mean Recall | 1T Mean Recall | 0T Mean Recall | dMeanRec (0T-11T) | 11T Mean F1 | 0T Mean F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Localized Motif / Core Regulatory (8 states) | 0.4920 | 0.3460 | 0.2847 | -0.2073 | 0.2069 | 0.0976 |
| Spotlight Localized (1_TssA, 9_EnhA1) | 0.6699 | 0.3782 | 0.2458 | -0.4242 | 0.3783 | 0.2017 |
| Broad / Distal Chromatin Domains (10 states) | 0.4759 | 0.1974 | 0.1681 | -0.3077 | 0.3490 | 0.1358 |
| Spotlight Broad/Distal (5_Tx, 12_ZNF, 13_Het, 16_ReprPC, 17_ReprPCWk) | 0.4298 | 0.2006 | 0.1574 | -0.2723 | 0.3639 | 0.1226 |

Job 14190918 started on:  g8
Start time:  Fri Jul 31 10:41:09 PDT 2026
 
Python location:
/u/home/a/aparikh/.conda/envs/luke/bin/python
Python 3.10.18
Checking GPU
Fri Jul 31 10:41:12 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.163.01             Driver Version: 550.163.01     CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla V100-PCIE-32GB           On  |   00000000:86:00.0 Off |                    0 |
| N/A   58C    P0             33W /  250W |       1MiB /  32768MiB |      0%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+
                                                                                         
+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
Checking torch GPU
CUDA available: True
GPU count: 1
GPU: Tesla V100-PCIE-32GB
Running script
[RANK 0] Detected kernel version 3.10.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
[RANK 0] Detected kernel version 3.10.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
  warn(f"Failed to load image Python extension: {e}")
Starting distributed training using '/u/home/a/aparikh/enformer/sample/binned_dataframe_IHECRE00001475/train_shards'...
Computing class weights from dataset...
Computed class weights: tensor([3.5639e-01, 2.6632e+00, 1.8283e-01, 1.9017e-01, 1.2044e-02, 1.2086e-02,
        1.8698e-01, 8.8324e-01, 1.8446e-01, 1.2460e+01, 2.1371e-02, 6.9642e-02,
        4.2292e-02, 2.9040e-01, 4.0520e-01, 2.6110e-02, 1.1690e-02, 1.8366e-03],
       device='cuda:0')
Epoch 1 | Step 0 | Loss: 0.2994
Epoch 1 | Step 10 | Loss: 2.9155
Epoch 1 | Step 20 | Loss: 2.9444
Epoch 1 | Step 30 | Loss: 2.9548
Epoch 1 | Step 40 | Loss: 2.8934
Epoch 1 | Step 50 | Loss: 2.8045
Epoch 1 | Step 60 | Loss: 2.8761
Epoch 1 | Step 70 | Loss: 2.6981
Epoch 1 | Step 80 | Loss: 2.6532
Epoch 1 | Step 90 | Loss: 2.6672
Epoch 1 | Step 100 | Loss: 2.5131
Epoch 1 | Step 110 | Loss: 2.6227
Epoch 1 | Step 120 | Loss: 2.6742
Epoch 1 | Step 130 | Loss: 2.6088
Epoch 1 | Step 140 | Loss: 2.3995
Epoch 1 | Step 150 | Loss: 2.4678
Epoch 1 | Step 160 | Loss: 2.2600
Epoch 1 | Step 170 | Loss: 2.4619
Epoch 1 | Step 180 | Loss: 2.2426
Epoch 1 | Step 190 | Loss: 2.2661
Epoch 1 | Step 200 | Loss: 2.1938
Epoch 1 | Step 210 | Loss: 2.2065
Epoch 1 | Step 220 | Loss: 2.2229
Epoch 1 | Step 230 | Loss: 2.0496
Epoch 1 | Step 240 | Loss: 2.1787
Epoch 1 | Step 250 | Loss: 2.0974
Epoch 1 | Step 260 | Loss: 2.4358
Epoch 1 | Step 270 | Loss: 2.2605
Epoch 1 | Step 280 | Loss: 2.0613
Epoch 1 | Step 290 | Loss: 2.2393
Epoch 1 | Step 300 | Loss: 2.0619
Epoch 1 | Step 310 | Loss: 2.2150
Epoch 1 | Step 320 | Loss: 2.0559
Epoch 1 | Step 330 | Loss: 1.9065
Epoch 1 | Step 340 | Loss: 2.5303
Epoch 1 | Step 350 | Loss: 1.9954
Epoch 1 | Step 360 | Loss: 1.6929
Epoch 1 | Step 370 | Loss: 2.2019
Epoch 1 | Step 380 | Loss: 1.6118
Epoch 1 | Step 390 | Loss: 1.4856
Epoch 1 | Step 400 | Loss: 2.0017
Epoch 1 | Step 410 | Loss: 2.1711
Epoch 1 | Step 420 | Loss: 1.8476
Epoch 1 | Step 430 | Loss: 1.8764
Epoch 1 | Step 440 | Loss: 1.6730
Epoch 1 | Step 450 | Loss: 1.8431
Epoch 1 | Step 460 | Loss: 1.7467
Epoch 1 | Step 470 | Loss: 1.7572
Epoch 1 | Step 480 | Loss: 1.7216
Epoch 1 | Step 490 | Loss: 1.6852
Epoch 1 | Step 500 | Loss: 2.1398
Epoch 1 | Step 510 | Loss: 1.4572
Epoch 1 | Step 520 | Loss: 1.6930
Epoch 1 | Step 530 | Loss: 1.5930
Epoch 1 | Step 540 | Loss: 1.6714
Epoch 1 | Step 550 | Loss: 1.2995
Epoch 1 | Step 560 | Loss: 1.6189
Epoch 1 | Step 570 | Loss: 1.3623
Epoch 1 | Step 580 | Loss: 1.6105
Epoch 1 | Step 590 | Loss: 1.5205
Epoch 1 | Step 600 | Loss: 1.6356
Epoch 1 | Step 610 | Loss: 1.1887
Epoch 1 | Step 620 | Loss: 1.6778
Epoch 1 | Step 630 | Loss: 1.6795
Epoch 1 | Step 640 | Loss: 1.6942
Epoch 1 | Step 650 | Loss: 1.4826
Epoch 1 | Step 660 | Loss: 1.4817
Epoch 1 | Step 670 | Loss: 1.7355
Epoch 1 | Step 680 | Loss: 1.4773
Epoch 1 | Step 690 | Loss: 1.7829
Epoch 1 | Step 700 | Loss: 1.3194
Epoch 1 | Step 710 | Loss: 1.5335
Epoch 1 | Step 720 | Loss: 1.5207
Epoch 1 | Step 730 | Loss: 1.5022
Epoch 1 | Step 740 | Loss: 1.4619
Epoch 1 | Step 750 | Loss: 1.3409
Epoch 1 | Step 760 | Loss: 1.5694
Epoch 1 | Step 770 | Loss: 1.1833
Epoch 1 | Step 780 | Loss: 1.2357
Epoch 1 | Step 790 | Loss: 1.2308
Epoch 1 | Step 800 | Loss: 1.2101
Epoch 1 | Step 810 | Loss: 1.6216
Epoch 1 | Step 820 | Loss: 1.2988
Epoch 1 | Step 830 | Loss: 1.4600
Epoch 1 | Step 840 | Loss: 1.6721
Epoch 1 | Step 850 | Loss: 1.4788
Epoch 1 | Step 860 | Loss: 1.2823
Epoch 1 | Step 870 | Loss: 1.2721
Epoch 1 | Step 880 | Loss: 1.5004
Epoch 1 | Step 890 | Loss: 1.3049
Epoch 1 | Step 900 | Loss: 1.5341
Epoch 1 | Step 910 | Loss: 1.3793
Epoch 1 | Step 920 | Loss: 1.5067
Epoch 1 | Step 930 | Loss: 1.4400
Epoch 1 | Step 940 | Loss: 1.3684
Epoch 1 | Step 950 | Loss: 1.7788
Epoch 1 | Step 960 | Loss: 1.8348
Epoch 1 | Step 970 | Loss: 1.6560
Epoch 1 | Step 980 | Loss: 1.5899
Epoch 1 | Step 990 | Loss: 1.3633
Epoch 1 | Step 1000 | Loss: 1.1681
Saving checkpoint to /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00001475/enformer_step_1000.pt...
Epoch 1 | Step 1010 | Loss: 1.5199
Epoch 1 | Step 1020 | Loss: 1.5817
Epoch 1 | Step 1030 | Loss: 1.0725
Epoch 1 | Step 1040 | Loss: 1.6106
Epoch 1 | Step 1050 | Loss: 1.3105
Epoch 1 | Step 1060 | Loss: 1.1751
Epoch 1 | Step 1070 | Loss: 1.2918
Epoch 1 | Step 1080 | Loss: 1.1392
Epoch 1 | Step 1090 | Loss: 1.1718
Epoch 1 | Step 1100 | Loss: 1.4570
Epoch 1 | Step 1110 | Loss: 1.2458
Epoch 1 | Step 1120 | Loss: 1.3686
Epoch 1 | Step 1130 | Loss: 1.4869
Epoch 1 | Step 1140 | Loss: 1.1101
Epoch 1 | Step 1150 | Loss: 1.5195
Epoch 1 | Step 1160 | Loss: 1.3959
Epoch 1 | Step 1170 | Loss: 1.1952
Epoch 1 | Step 1180 | Loss: 1.2372
Epoch 1 | Step 1190 | Loss: 1.2520
Epoch 1 | Step 1200 | Loss: 1.1296
Epoch 1 | Step 1210 | Loss: 1.4786
Epoch 1 | Step 1220 | Loss: 1.4405
Epoch 1 | Step 1230 | Loss: 1.0198
Epoch 1 | Step 1240 | Loss: 1.4163
Epoch 1 | Step 1250 | Loss: 1.1762
Epoch 1 | Step 1260 | Loss: 1.2365
Epoch 1 | Step 1270 | Loss: 1.3410
Epoch 1 | Step 1280 | Loss: 1.4025
Epoch 1 | Step 1290 | Loss: 1.2972
Epoch 1 | Step 1300 | Loss: 1.3176
Epoch 1 | Step 1310 | Loss: 1.1055
Epoch 1 | Step 1320 | Loss: 1.3957
Epoch 1 | Step 1330 | Loss: 0.9848
Epoch 1 | Step 1340 | Loss: 1.2914
Epoch 1 | Step 1350 | Loss: 1.4473
Epoch 1 | Step 1360 | Loss: 1.1256
Epoch 1 | Step 1370 | Loss: 1.2468
Epoch 1 | Step 1380 | Loss: 1.1168
Epoch 1 | Step 1390 | Loss: 1.3468
Epoch 1 | Step 1400 | Loss: 1.1334
Epoch 1 | Step 1410 | Loss: 1.3276
Epoch 1 | Step 1420 | Loss: 1.1943
Epoch 1 | Step 1430 | Loss: 1.3317
Epoch 1 | Step 1440 | Loss: 1.4239
Epoch 1 | Step 1450 | Loss: 1.4409
Epoch 1 | Step 1460 | Loss: 1.2229
Epoch 1 | Step 1470 | Loss: 1.2528
Epoch 1 | Step 1480 | Loss: 0.9516
Epoch 1 | Step 1490 | Loss: 1.1987
Epoch 1 | Step 1500 | Loss: 1.5002
Epoch 1 | Step 1510 | Loss: 1.4820
Epoch 1 | Step 1520 | Loss: 1.2367
Epoch 1 | Step 1530 | Loss: 1.0116
Epoch 1 | Step 1540 | Loss: 1.3366
Epoch 1 | Step 1550 | Loss: 1.0799
Epoch 1 | Step 1560 | Loss: 1.4458
Epoch 1 | Step 1570 | Loss: 1.2085
Epoch 1 | Step 1580 | Loss: 1.1034
Epoch 1 | Step 1590 | Loss: 1.2432
Epoch 1 | Step 1600 | Loss: 1.0598
Epoch 1 | Step 1610 | Loss: 1.2198
Epoch 1 | Step 1620 | Loss: 1.1598
Epoch 1 | Step 1630 | Loss: 1.1670
Epoch 1 | Step 1640 | Loss: 1.2449
Epoch 1 | Step 1650 | Loss: 1.2526
Epoch 1 | Step 1660 | Loss: 1.0056
Epoch 1 | Step 1670 | Loss: 1.4710
Epoch 1 | Step 1680 | Loss: 1.5114
Epoch 1 | Step 1690 | Loss: 1.3361
Epoch 1 | Step 1700 | Loss: 1.4484
Epoch 1 | Step 1710 | Loss: 1.1085
Epoch 1 | Step 1720 | Loss: 1.2615
Epoch 1 | Step 1730 | Loss: 0.9654
Epoch 1 | Step 1740 | Loss: 1.3661
Epoch 1 | Step 1750 | Loss: 1.0456
Epoch 1 | Step 1760 | Loss: 1.0711
Epoch 1 | Step 1770 | Loss: 1.6271
Epoch 1 | Step 1780 | Loss: 0.9091
Epoch 1 | Step 1790 | Loss: 1.0748
Epoch 1 | Step 1800 | Loss: 1.3630
Epoch 1 | Step 1810 | Loss: 1.2334
Epoch 1 | Step 1820 | Loss: 1.0276
Epoch 1 | Step 1830 | Loss: 1.0200
Epoch 1 | Step 1840 | Loss: 1.4739
Epoch 1 | Step 1850 | Loss: 0.9684
Epoch 1 | Step 1860 | Loss: 1.0287
Epoch 1 | Step 1870 | Loss: 1.3478
Epoch 1 | Step 1880 | Loss: 1.2446
Epoch 1 | Step 1890 | Loss: 1.0367
Epoch 1 | Step 1900 | Loss: 1.0465
Epoch 1 | Step 1910 | Loss: 1.0086
Epoch 1 | Step 1920 | Loss: 1.2343
Epoch 1 | Step 1930 | Loss: 0.8527
Epoch 1 | Step 1940 | Loss: 1.0460
Epoch 1 | Step 1950 | Loss: 0.9865
Epoch 1 | Step 1960 | Loss: 0.8153
Epoch 1 | Step 1970 | Loss: 1.1631
Epoch 1 | Step 1980 | Loss: 1.1194
Epoch 1 | Step 1990 | Loss: 1.7721
Epoch 1 | Step 2000 | Loss: 0.9992
Saving checkpoint to /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00001475/enformer_step_2000.pt...
Epoch 1 | Step 2010 | Loss: 1.3036
Epoch 1 | Step 2020 | Loss: 1.1924
Epoch 1 | Step 2030 | Loss: 1.6273
Epoch 1 | Step 2040 | Loss: 0.9263
Epoch 1 | Step 2050 | Loss: 1.3074
Epoch 1 | Step 2060 | Loss: 0.7323
Epoch 1 | Step 2070 | Loss: 1.0268
Epoch 1 | Step 2080 | Loss: 0.9746
Epoch 1 | Step 2090 | Loss: 1.0675
Epoch 1 | Step 2100 | Loss: 1.0901
Epoch 1 | Step 2110 | Loss: 1.2910
Epoch 1 | Step 2120 | Loss: 0.9159
Epoch 1 | Step 2130 | Loss: 1.1878
Epoch 1 | Step 2140 | Loss: 1.2193
Epoch 1 | Step 2150 | Loss: 0.9353
Epoch 1 | Step 2160 | Loss: 0.9422
Epoch 1 | Step 2170 | Loss: 1.1251
Epoch 1 | Step 2180 | Loss: 1.3000
Epoch 1 | Step 2190 | Loss: 0.9104
Epoch 1 | Step 2200 | Loss: 1.0492
Epoch 1 | Step 2210 | Loss: 1.0308
Epoch 1 | Step 2220 | Loss: 1.1200
Epoch 1 | Step 2230 | Loss: 1.0778
Epoch 1 | Step 2240 | Loss: 0.9111
Epoch 1 | Step 2250 | Loss: 1.0840
Epoch 1 | Step 2260 | Loss: 1.3263
Epoch 1 | Step 2270 | Loss: 0.7787
Epoch 1 | Step 2280 | Loss: 1.1853
Epoch 1 | Step 2290 | Loss: 1.0474
Epoch 1 | Step 2300 | Loss: 1.0560
Epoch 1 | Step 2310 | Loss: 0.9548
Epoch 1 | Step 2320 | Loss: 1.0866
Epoch 1 | Step 2330 | Loss: 0.8783
Epoch 1 | Step 2340 | Loss: 1.2152
Epoch 1 | Step 2350 | Loss: 0.9415
Epoch 1 | Step 2360 | Loss: 1.1886
Epoch 1 | Step 2370 | Loss: 1.7029
Epoch 1 | Step 2380 | Loss: 0.9564
Epoch 1 | Step 2390 | Loss: 1.0027
Epoch 1 | Step 2400 | Loss: 0.9988
Epoch 1 | Step 2410 | Loss: 1.1133
Epoch 1 | Step 2420 | Loss: 1.4048
Epoch 1 | Step 2430 | Loss: 0.9904
Epoch 1 | Step 2440 | Loss: 1.3153
Epoch 1 | Step 2450 | Loss: 1.1149
Epoch 1 | Step 2460 | Loss: 0.8778
Epoch 1 | Step 2470 | Loss: 0.8509
Epoch 1 | Step 2480 | Loss: 1.0488
Epoch 1 | Step 2490 | Loss: 0.7421
Epoch 1 | Step 2500 | Loss: 0.8548
Epoch 1 | Step 2510 | Loss: 0.9407
Epoch 1 | Step 2520 | Loss: 0.9032
Epoch 1 | Step 2530 | Loss: 1.3167
Epoch 1 | Step 2540 | Loss: 1.0492
Epoch 1 | Step 2550 | Loss: 1.0965
Epoch 1 | Step 2560 | Loss: 0.9503
Epoch 1 | Step 2570 | Loss: 1.0146
Epoch 1 | Step 2580 | Loss: 1.1412
Epoch 1 | Step 2590 | Loss: 1.2581
Epoch 1 | Step 2600 | Loss: 1.4073
Epoch 1 | Step 2610 | Loss: 1.1503
Epoch 1 | Step 2620 | Loss: 1.0547
Epoch 1 | Step 2630 | Loss: 1.2551
Epoch 1 | Step 2640 | Loss: 1.2301
Epoch 1 | Step 2650 | Loss: 0.8095
Epoch 1 | Step 2660 | Loss: 1.1534
Epoch 1 | Step 2670 | Loss: 1.0323
Epoch 1 | Step 2680 | Loss: 1.0999
Epoch 1 | Step 2690 | Loss: 1.1839
Epoch 1 | Step 2700 | Loss: 1.0877
Epoch 1 | Step 2710 | Loss: 0.8382
Epoch 1 | Step 2720 | Loss: 1.0589
Epoch 1 | Step 2730 | Loss: 1.1641
Epoch 1 | Step 2740 | Loss: 0.9177
Epoch 1 | Step 2750 | Loss: 0.9757
Epoch 1 | Step 2760 | Loss: 0.8534
Epoch 1 | Step 2770 | Loss: 1.1799
Epoch 1 | Step 2780 | Loss: 0.9545
Epoch 1 | Step 2790 | Loss: 0.9040
Epoch 1 | Step 2800 | Loss: 1.5251
Epoch 1 | Step 2810 | Loss: 0.9744
Epoch 1 | Step 2820 | Loss: 0.9555
Epoch 1 | Step 2830 | Loss: 0.9369
Epoch 1 | Step 2840 | Loss: 1.2035
Epoch 1 | Step 2850 | Loss: 0.9879
Epoch 1 | Step 2860 | Loss: 1.1331
Epoch 1 | Step 2870 | Loss: 0.9124
Epoch 1 | Step 2880 | Loss: 0.8609
Epoch 1 | Step 2890 | Loss: 1.4804
Epoch 1 | Step 2900 | Loss: 1.1557
Epoch 1 | Step 2910 | Loss: 0.9577
Epoch 1 | Step 2920 | Loss: 1.4002
Epoch 1 | Step 2930 | Loss: 0.8294
Epoch 1 | Step 2940 | Loss: 1.0334
Epoch 1 | Step 2950 | Loss: 1.0815
Epoch 1 | Step 2960 | Loss: 0.9060
Epoch 1 | Step 2970 | Loss: 1.0259
Epoch 1 | Step 2980 | Loss: 1.1605
Epoch 1 | Step 2990 | Loss: 1.1791
Epoch 1 | Step 3000 | Loss: 0.9318
Saving checkpoint to /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00001475/enformer_step_3000.pt...
Epoch 1 | Step 3010 | Loss: 1.0014
Epoch 1 | Step 3020 | Loss: 0.8350
Epoch 1 | Step 3030 | Loss: 1.0017
Epoch 1 | Step 3040 | Loss: 0.8655
Epoch 1 | Step 3050 | Loss: 1.3762
Epoch 1 | Step 3060 | Loss: 1.2560
Epoch 1 | Step 3070 | Loss: 1.0582
Epoch 1 | Step 3080 | Loss: 0.7910
Epoch 1 | Step 3090 | Loss: 1.3694
Epoch 1 | Step 3100 | Loss: 1.0307
Epoch 1 | Step 3110 | Loss: 0.8724
Epoch 1 | Step 3120 | Loss: 1.0553
Epoch 1 | Step 3130 | Loss: 1.0854
Epoch 1 | Step 3140 | Loss: 0.9660
Epoch 1 | Step 3150 | Loss: 0.8899
Epoch 1 | Step 3160 | Loss: 1.4601
Epoch 1 | Step 3170 | Loss: 1.0253
Epoch 1 | Step 3180 | Loss: 1.1065
Epoch 1 | Step 3190 | Loss: 1.2361
Epoch 1 | Step 3200 | Loss: 1.0834
Epoch 1 | Step 3210 | Loss: 0.7929
Epoch 1 | Step 3220 | Loss: 0.9129
Epoch 1 | Step 3230 | Loss: 0.9534
--- Epoch 1 Validation Loss: 1.3158 ---
Model saved to /u/home/a/aparikh/enformer/playground/playground/enformer_IHECRE00001475.pt
Training complete.
 
Job 14190918 ended on:  g8
End time:  Fri Jul 31 11:44:17 PDT 2026
 

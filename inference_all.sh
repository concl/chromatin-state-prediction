Job 14381999 started on:  g8
Start time:  Mon Aug 17 09:09:24 PDT 2026
 
Python location:
/u/home/a/aparikh/.conda/envs/luke/bin/python
Python 3.10.18
Checking GPU
Mon Aug 17 09:09:26 2026       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.163.01             Driver Version: 550.163.01     CUDA Version: 12.4     |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  Tesla V100-PCIE-32GB           On  |   00000000:86:00.0 Off |                    0 |
| N/A   36C    P0             27W /  250W |       1MiB /  32768MiB |      0%      Default |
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
Running inference
[RANK 0] Detected kernel version 3.10.0, which is below the recommended minimum of 5.5.0; this can cause the process to hang. It is recommended to upgrade the kernel to the minimum version or higher.
/u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/io/image.py:13: UserWarning: Failed to load image Python extension: /u/home/a/aparikh/.conda/envs/luke/lib/python3.10/site-packages/torchvision/image.so: undefined symbol: _ZN3c1017RegisterOperatorsD1Ev
  warn(f"Failed to load image Python extension: {e}")
Using device: cuda
Chromosomes to process: ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6', 'chr7', 'chr8', 'chr9', 'chr10', 'chr11', 'chr12', 'chr13', 'chr14', 'chr15', 'chr16', 'chr17', 'chr18', 'chr19', 'chr20', 'chr21', 'chr22', 'chrX', 'chrY']
Genome directory: /u/home/a/aparikh/enformer/sample/human_genome
Loading model from /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00001475/enformer_IHECRE00001475.pt ...
  Model loaded successfully.

============================================================
Processing chr1 ...
  Sequence length: 248,956,422 bp
  ... 50 windows processed (5.7 Mbp, 2.3%)
  ... 100 windows processed (11.5 Mbp, 4.6%)
  ... 150 windows processed (17.2 Mbp, 6.9%)
  ... 200 windows processed (22.9 Mbp, 9.2%)
  ... 250 windows processed (28.7 Mbp, 11.5%)
  ... 300 windows processed (34.4 Mbp, 13.8%)
  ... 350 windows processed (40.1 Mbp, 16.1%)
  ... 400 windows processed (45.9 Mbp, 18.4%)
  ... 450 windows processed (51.6 Mbp, 20.7%)
  ... 500 windows processed (57.3 Mbp, 23.0%)
  ... 550 windows processed (63.1 Mbp, 25.3%)
  ... 600 windows processed (68.8 Mbp, 27.6%)
  ... 650 windows processed (74.5 Mbp, 29.9%)
  ... 700 windows processed (80.3 Mbp, 32.2%)
  ... 750 windows processed (86.0 Mbp, 34.6%)
  ... 800 windows processed (91.8 Mbp, 36.9%)
  ... 850 windows processed (97.5 Mbp, 39.2%)
  ... 900 windows processed (103.2 Mbp, 41.5%)
  ... 950 windows processed (109.0 Mbp, 43.8%)
  ... 1000 windows processed (114.7 Mbp, 46.1%)
  ... 1050 windows processed (120.4 Mbp, 48.4%)
  ... 1100 windows processed (126.2 Mbp, 50.7%)
  ... 1150 windows processed (131.9 Mbp, 53.0%)
  ... 1200 windows processed (137.6 Mbp, 55.3%)
  ... 1250 windows processed (143.4 Mbp, 57.6%)
  ... 1300 windows processed (149.1 Mbp, 59.9%)
  ... 1350 windows processed (154.8 Mbp, 62.2%)
  ... 1400 windows processed (160.6 Mbp, 64.5%)
  ... 1450 windows processed (166.3 Mbp, 66.8%)
  ... 1500 windows processed (172.0 Mbp, 69.1%)
  ... 1550 windows processed (177.8 Mbp, 71.4%)
  ... 1600 windows processed (183.5 Mbp, 73.7%)
  ... 1650 windows processed (189.2 Mbp, 76.0%)
  ... 1700 windows processed (195.0 Mbp, 78.3%)
  ... 1750 windows processed (200.7 Mbp, 80.6%)
  ... 1800 windows processed (206.4 Mbp, 82.9%)
  ... 1850 windows processed (212.2 Mbp, 85.2%)
  ... 1900 windows processed (217.9 Mbp, 87.5%)
  ... 1950 windows processed (223.6 Mbp, 89.8%)
  ... 2000 windows processed (229.4 Mbp, 92.1%)
  ... 2050 windows processed (235.1 Mbp, 94.4%)
  ... 2100 windows processed (240.8 Mbp, 96.7%)
  ... 2150 windows processed (246.6 Mbp, 99.0%)
  chr1: 2170 windows → 1,944,320 raw bins
  After merging: 85,875 intervals

============================================================
Processing chr2 ...
  Sequence length: 242,193,529 bp
  ... 50 windows processed (5.7 Mbp, 2.4%)
  ... 100 windows processed (11.5 Mbp, 4.7%)
  ... 150 windows processed (17.2 Mbp, 7.1%)
  ... 200 windows processed (22.9 Mbp, 9.5%)
  ... 250 windows processed (28.7 Mbp, 11.8%)
  ... 300 windows processed (34.4 Mbp, 14.2%)
  ... 350 windows processed (40.1 Mbp, 16.6%)
  ... 400 windows processed (45.9 Mbp, 18.9%)
  ... 450 windows processed (51.6 Mbp, 21.3%)
  ... 500 windows processed (57.3 Mbp, 23.7%)
  ... 550 windows processed (63.1 Mbp, 26.0%)
  ... 600 windows processed (68.8 Mbp, 28.4%)
  ... 650 windows processed (74.5 Mbp, 30.8%)
  ... 700 windows processed (80.3 Mbp, 33.1%)
  ... 750 windows processed (86.0 Mbp, 35.5%)
  ... 800 windows processed (91.8 Mbp, 37.9%)
  ... 850 windows processed (97.5 Mbp, 40.3%)
  ... 900 windows processed (103.2 Mbp, 42.6%)
  ... 950 windows processed (109.0 Mbp, 45.0%)
  ... 1000 windows processed (114.7 Mbp, 47.4%)
  ... 1050 windows processed (120.4 Mbp, 49.7%)
  ... 1100 windows processed (126.2 Mbp, 52.1%)
  ... 1150 windows processed (131.9 Mbp, 54.5%)
  ... 1200 windows processed (137.6 Mbp, 56.8%)
  ... 1250 windows processed (143.4 Mbp, 59.2%)
  ... 1300 windows processed (149.1 Mbp, 61.6%)
  ... 1350 windows processed (154.8 Mbp, 63.9%)
  ... 1400 windows processed (160.6 Mbp, 66.3%)
  ... 1450 windows processed (166.3 Mbp, 68.7%)
  ... 1500 windows processed (172.0 Mbp, 71.0%)
  ... 1550 windows processed (177.8 Mbp, 73.4%)
  ... 1600 windows processed (183.5 Mbp, 75.8%)
  ... 1650 windows processed (189.2 Mbp, 78.1%)
  ... 1700 windows processed (195.0 Mbp, 80.5%)
  ... 1750 windows processed (200.7 Mbp, 82.9%)
  ... 1800 windows processed (206.4 Mbp, 85.2%)
  ... 1850 windows processed (212.2 Mbp, 87.6%)
  ... 1900 windows processed (217.9 Mbp, 90.0%)
  ... 1950 windows processed (223.6 Mbp, 92.3%)
  ... 2000 windows processed (229.4 Mbp, 94.7%)
  ... 2050 windows processed (235.1 Mbp, 97.1%)
  ... 2100 windows processed (240.8 Mbp, 99.4%)
  chr2: 2111 windows → 1,891,456 raw bins
  After merging: 87,587 intervals

============================================================
Processing chr3 ...
  Sequence length: 198,295,559 bp
  ... 50 windows processed (5.7 Mbp, 2.9%)
  ... 100 windows processed (11.5 Mbp, 5.8%)
  ... 150 windows processed (17.2 Mbp, 8.7%)
  ... 200 windows processed (22.9 Mbp, 11.6%)
  ... 250 windows processed (28.7 Mbp, 14.5%)
  ... 300 windows processed (34.4 Mbp, 17.4%)
  ... 350 windows processed (40.1 Mbp, 20.2%)
  ... 400 windows processed (45.9 Mbp, 23.1%)
  ... 450 windows processed (51.6 Mbp, 26.0%)
  ... 500 windows processed (57.3 Mbp, 28.9%)
  ... 550 windows processed (63.1 Mbp, 31.8%)
  ... 600 windows processed (68.8 Mbp, 34.7%)
  ... 650 windows processed (74.5 Mbp, 37.6%)
  ... 700 windows processed (80.3 Mbp, 40.5%)
  ... 750 windows processed (86.0 Mbp, 43.4%)
  ... 800 windows processed (91.8 Mbp, 46.3%)
  ... 850 windows processed (97.5 Mbp, 49.2%)
  ... 900 windows processed (103.2 Mbp, 52.1%)
  ... 950 windows processed (109.0 Mbp, 54.9%)
  ... 1000 windows processed (114.7 Mbp, 57.8%)
  ... 1050 windows processed (120.4 Mbp, 60.7%)
  ... 1100 windows processed (126.2 Mbp, 63.6%)
  ... 1150 windows processed (131.9 Mbp, 66.5%)
  ... 1200 windows processed (137.6 Mbp, 69.4%)
  ... 1250 windows processed (143.4 Mbp, 72.3%)
  ... 1300 windows processed (149.1 Mbp, 75.2%)
  ... 1350 windows processed (154.8 Mbp, 78.1%)
  ... 1400 windows processed (160.6 Mbp, 81.0%)
  ... 1450 windows processed (166.3 Mbp, 83.9%)
  ... 1500 windows processed (172.0 Mbp, 86.8%)
  ... 1550 windows processed (177.8 Mbp, 89.6%)
  ... 1600 windows processed (183.5 Mbp, 92.5%)
  ... 1650 windows processed (189.2 Mbp, 95.4%)
  ... 1700 windows processed (195.0 Mbp, 98.3%)
  chr3: 1728 windows → 1,548,288 raw bins
  After merging: 66,234 intervals

============================================================
Processing chr4 ...
  Sequence length: 190,214,555 bp
  ... 50 windows processed (5.7 Mbp, 3.0%)
  ... 100 windows processed (11.5 Mbp, 6.0%)
  ... 150 windows processed (17.2 Mbp, 9.0%)
  ... 200 windows processed (22.9 Mbp, 12.1%)
  ... 250 windows processed (28.7 Mbp, 15.1%)
  ... 300 windows processed (34.4 Mbp, 18.1%)
  ... 350 windows processed (40.1 Mbp, 21.1%)
  ... 400 windows processed (45.9 Mbp, 24.1%)
  ... 450 windows processed (51.6 Mbp, 27.1%)
  ... 500 windows processed (57.3 Mbp, 30.1%)
  ... 550 windows processed (63.1 Mbp, 33.2%)
  ... 600 windows processed (68.8 Mbp, 36.2%)
  ... 650 windows processed (74.5 Mbp, 39.2%)
  ... 700 windows processed (80.3 Mbp, 42.2%)
  ... 750 windows processed (86.0 Mbp, 45.2%)
  ... 800 windows processed (91.8 Mbp, 48.2%)
  ... 850 windows processed (97.5 Mbp, 51.2%)
  ... 900 windows processed (103.2 Mbp, 54.3%)
  ... 950 windows processed (109.0 Mbp, 57.3%)
  ... 1000 windows processed (114.7 Mbp, 60.3%)
  ... 1050 windows processed (120.4 Mbp, 63.3%)
  ... 1100 windows processed (126.2 Mbp, 66.3%)
  ... 1150 windows processed (131.9 Mbp, 69.3%)
  ... 1200 windows processed (137.6 Mbp, 72.4%)
  ... 1250 windows processed (143.4 Mbp, 75.4%)
  ... 1300 windows processed (149.1 Mbp, 78.4%)
  ... 1350 windows processed (154.8 Mbp, 81.4%)
  ... 1400 windows processed (160.6 Mbp, 84.4%)
  ... 1450 windows processed (166.3 Mbp, 87.4%)
  ... 1500 windows processed (172.0 Mbp, 90.4%)
  ... 1550 windows processed (177.8 Mbp, 93.5%)
  ... 1600 windows processed (183.5 Mbp, 96.5%)
  ... 1650 windows processed (189.2 Mbp, 99.5%)
  chr4: 1657 windows → 1,484,672 raw bins
  After merging: 54,374 intervals

============================================================
Processing chr5 ...
  Sequence length: 181,538,259 bp
  ... 50 windows processed (5.7 Mbp, 3.2%)
  ... 100 windows processed (11.5 Mbp, 6.3%)
  ... 150 windows processed (17.2 Mbp, 9.5%)
  ... 200 windows processed (22.9 Mbp, 12.6%)
  ... 250 windows processed (28.7 Mbp, 15.8%)
  ... 300 windows processed (34.4 Mbp, 19.0%)
  ... 350 windows processed (40.1 Mbp, 22.1%)
  ... 400 windows processed (45.9 Mbp, 25.3%)
  ... 450 windows processed (51.6 Mbp, 28.4%)
  ... 500 windows processed (57.3 Mbp, 31.6%)
  ... 550 windows processed (63.1 Mbp, 34.7%)
  ... 600 windows processed (68.8 Mbp, 37.9%)
  ... 650 windows processed (74.5 Mbp, 41.1%)
  ... 700 windows processed (80.3 Mbp, 44.2%)
  ... 750 windows processed (86.0 Mbp, 47.4%)
  ... 800 windows processed (91.8 Mbp, 50.5%)
  ... 850 windows processed (97.5 Mbp, 53.7%)
  ... 900 windows processed (103.2 Mbp, 56.9%)
  ... 950 windows processed (109.0 Mbp, 60.0%)
  ... 1000 windows processed (114.7 Mbp, 63.2%)
  ... 1050 windows processed (120.4 Mbp, 66.3%)
  ... 1100 windows processed (126.2 Mbp, 69.5%)
  ... 1150 windows processed (131.9 Mbp, 72.7%)
  ... 1200 windows processed (137.6 Mbp, 75.8%)
  ... 1250 windows processed (143.4 Mbp, 79.0%)
  ... 1300 windows processed (149.1 Mbp, 82.1%)
  ... 1350 windows processed (154.8 Mbp, 85.3%)
  ... 1400 windows processed (160.6 Mbp, 88.4%)
  ... 1450 windows processed (166.3 Mbp, 91.6%)
  ... 1500 windows processed (172.0 Mbp, 94.8%)
  ... 1550 windows processed (177.8 Mbp, 97.9%)
  chr5: 1582 windows → 1,417,472 raw bins
  After merging: 60,784 intervals

============================================================
Processing chr6 ...
  Sequence length: 170,805,979 bp
  ... 50 windows processed (5.7 Mbp, 3.4%)
  ... 100 windows processed (11.5 Mbp, 6.7%)
  ... 150 windows processed (17.2 Mbp, 10.1%)
  ... 200 windows processed (22.9 Mbp, 13.4%)
  ... 250 windows processed (28.7 Mbp, 16.8%)
  ... 300 windows processed (34.4 Mbp, 20.1%)
  ... 350 windows processed (40.1 Mbp, 23.5%)
  ... 400 windows processed (45.9 Mbp, 26.9%)
  ... 450 windows processed (51.6 Mbp, 30.2%)
  ... 500 windows processed (57.3 Mbp, 33.6%)
  ... 550 windows processed (63.1 Mbp, 36.9%)
  ... 600 windows processed (68.8 Mbp, 40.3%)
  ... 650 windows processed (74.5 Mbp, 43.6%)
  ... 700 windows processed (80.3 Mbp, 47.0%)
  ... 750 windows processed (86.0 Mbp, 50.4%)
  ... 800 windows processed (91.8 Mbp, 53.7%)
  ... 850 windows processed (97.5 Mbp, 57.1%)
  ... 900 windows processed (103.2 Mbp, 60.4%)
  ... 950 windows processed (109.0 Mbp, 63.8%)
  ... 1000 windows processed (114.7 Mbp, 67.1%)
  ... 1050 windows processed (120.4 Mbp, 70.5%)
  ... 1100 windows processed (126.2 Mbp, 73.9%)
  ... 1150 windows processed (131.9 Mbp, 77.2%)
  ... 1200 windows processed (137.6 Mbp, 80.6%)
  ... 1250 windows processed (143.4 Mbp, 83.9%)
  ... 1300 windows processed (149.1 Mbp, 87.3%)
  ... 1350 windows processed (154.8 Mbp, 90.6%)
  ... 1400 windows processed (160.6 Mbp, 94.0%)
  ... 1450 windows processed (166.3 Mbp, 97.4%)
  chr6: 1488 windows → 1,333,248 raw bins
  After merging: 65,114 intervals

============================================================
Processing chr7 ...
  Sequence length: 159,345,973 bp
  ... 50 windows processed (5.7 Mbp, 3.6%)
  ... 100 windows processed (11.5 Mbp, 7.2%)
  ... 150 windows processed (17.2 Mbp, 10.8%)
  ... 200 windows processed (22.9 Mbp, 14.4%)
  ... 250 windows processed (28.7 Mbp, 18.0%)
  ... 300 windows processed (34.4 Mbp, 21.6%)
  ... 350 windows processed (40.1 Mbp, 25.2%)
  ... 400 windows processed (45.9 Mbp, 28.8%)
  ... 450 windows processed (51.6 Mbp, 32.4%)
  ... 500 windows processed (57.3 Mbp, 36.0%)
  ... 550 windows processed (63.1 Mbp, 39.6%)
  ... 600 windows processed (68.8 Mbp, 43.2%)
  ... 650 windows processed (74.5 Mbp, 46.8%)
  ... 700 windows processed (80.3 Mbp, 50.4%)
  ... 750 windows processed (86.0 Mbp, 54.0%)
  ... 800 windows processed (91.8 Mbp, 57.6%)
  ... 850 windows processed (97.5 Mbp, 61.2%)
  ... 900 windows processed (103.2 Mbp, 64.8%)
  ... 950 windows processed (109.0 Mbp, 68.4%)
  ... 1000 windows processed (114.7 Mbp, 72.0%)
  ... 1050 windows processed (120.4 Mbp, 75.6%)
  ... 1100 windows processed (126.2 Mbp, 79.2%)
  ... 1150 windows processed (131.9 Mbp, 82.8%)
  ... 1200 windows processed (137.6 Mbp, 86.4%)
  ... 1250 windows processed (143.4 Mbp, 90.0%)
  ... 1300 windows processed (149.1 Mbp, 93.6%)
  ... 1350 windows processed (154.8 Mbp, 97.2%)
  chr7: 1388 windows → 1,243,648 raw bins
  After merging: 60,678 intervals

============================================================
Processing chr8 ...
  Sequence length: 145,138,636 bp
  ... 50 windows processed (5.7 Mbp, 4.0%)
  ... 100 windows processed (11.5 Mbp, 7.9%)
  ... 150 windows processed (17.2 Mbp, 11.9%)
  ... 200 windows processed (22.9 Mbp, 15.8%)
  ... 250 windows processed (28.7 Mbp, 19.8%)
  ... 300 windows processed (34.4 Mbp, 23.7%)
  ... 350 windows processed (40.1 Mbp, 27.7%)
  ... 400 windows processed (45.9 Mbp, 31.6%)
  ... 450 windows processed (51.6 Mbp, 35.6%)
  ... 500 windows processed (57.3 Mbp, 39.5%)
  ... 550 windows processed (63.1 Mbp, 43.5%)
  ... 600 windows processed (68.8 Mbp, 47.4%)
  ... 650 windows processed (74.5 Mbp, 51.4%)
  ... 700 windows processed (80.3 Mbp, 55.3%)
  ... 750 windows processed (86.0 Mbp, 59.3%)
  ... 800 windows processed (91.8 Mbp, 63.2%)
  ... 850 windows processed (97.5 Mbp, 67.2%)
  ... 900 windows processed (103.2 Mbp, 71.1%)
  ... 950 windows processed (109.0 Mbp, 75.1%)
  ... 1000 windows processed (114.7 Mbp, 79.0%)
  ... 1050 windows processed (120.4 Mbp, 83.0%)
  ... 1100 windows processed (126.2 Mbp, 86.9%)
  ... 1150 windows processed (131.9 Mbp, 90.9%)
  ... 1200 windows processed (137.6 Mbp, 94.8%)
  ... 1250 windows processed (143.4 Mbp, 98.8%)
  chr8: 1264 windows → 1,132,544 raw bins
  After merging: 51,549 intervals

============================================================
Processing chr9 ...
  Sequence length: 138,394,717 bp
  ... 50 windows processed (5.7 Mbp, 4.1%)
  ... 100 windows processed (11.5 Mbp, 8.3%)
  ... 150 windows processed (17.2 Mbp, 12.4%)
  ... 200 windows processed (22.9 Mbp, 16.6%)
  ... 250 windows processed (28.7 Mbp, 20.7%)
  ... 300 windows processed (34.4 Mbp, 24.9%)
  ... 350 windows processed (40.1 Mbp, 29.0%)
  ... 400 windows processed (45.9 Mbp, 33.1%)
  ... 450 windows processed (51.6 Mbp, 37.3%)
  ... 500 windows processed (57.3 Mbp, 41.4%)
  ... 550 windows processed (63.1 Mbp, 45.6%)
  ... 600 windows processed (68.8 Mbp, 49.7%)
  ... 650 windows processed (74.5 Mbp, 53.9%)
  ... 700 windows processed (80.3 Mbp, 58.0%)
  ... 750 windows processed (86.0 Mbp, 62.2%)
  ... 800 windows processed (91.8 Mbp, 66.3%)
  ... 850 windows processed (97.5 Mbp, 70.4%)
  ... 900 windows processed (103.2 Mbp, 74.6%)
  ... 950 windows processed (109.0 Mbp, 78.7%)
  ... 1000 windows processed (114.7 Mbp, 82.9%)
  ... 1050 windows processed (120.4 Mbp, 87.0%)
  ... 1100 windows processed (126.2 Mbp, 91.2%)
  ... 1150 windows processed (131.9 Mbp, 95.3%)
  ... 1200 windows processed (137.6 Mbp, 99.4%)
  chr9: 1205 windows → 1,079,680 raw bins
  After merging: 49,566 intervals

============================================================
Processing chr10 ...
  Sequence length: 133,797,422 bp
  ... 50 windows processed (5.7 Mbp, 4.3%)
  ... 100 windows processed (11.5 Mbp, 8.6%)
  ... 150 windows processed (17.2 Mbp, 12.9%)
  ... 200 windows processed (22.9 Mbp, 17.1%)
  ... 250 windows processed (28.7 Mbp, 21.4%)
  ... 300 windows processed (34.4 Mbp, 25.7%)
  ... 350 windows processed (40.1 Mbp, 30.0%)
  ... 400 windows processed (45.9 Mbp, 34.3%)
  ... 450 windows processed (51.6 Mbp, 38.6%)
  ... 500 windows processed (57.3 Mbp, 42.9%)
  ... 550 windows processed (63.1 Mbp, 47.1%)
  ... 600 windows processed (68.8 Mbp, 51.4%)
  ... 650 windows processed (74.5 Mbp, 55.7%)
  ... 700 windows processed (80.3 Mbp, 60.0%)
  ... 750 windows processed (86.0 Mbp, 64.3%)
  ... 800 windows processed (91.8 Mbp, 68.6%)
  ... 850 windows processed (97.5 Mbp, 72.9%)
  ... 900 windows processed (103.2 Mbp, 77.1%)
  ... 950 windows processed (109.0 Mbp, 81.4%)
  ... 1000 windows processed (114.7 Mbp, 85.7%)
  ... 1050 windows processed (120.4 Mbp, 90.0%)
  ... 1100 windows processed (126.2 Mbp, 94.3%)
  ... 1150 windows processed (131.9 Mbp, 98.6%)
  chr10: 1165 windows → 1,043,840 raw bins
  After merging: 54,470 intervals

============================================================
Processing chr11 ...
  Sequence length: 135,086,622 bp
  ... 50 windows processed (5.7 Mbp, 4.2%)
  ... 100 windows processed (11.5 Mbp, 8.5%)
  ... 150 windows processed (17.2 Mbp, 12.7%)
  ... 200 windows processed (22.9 Mbp, 17.0%)
  ... 250 windows processed (28.7 Mbp, 21.2%)
  ... 300 windows processed (34.4 Mbp, 25.5%)
  ... 350 windows processed (40.1 Mbp, 29.7%)
  ... 400 windows processed (45.9 Mbp, 34.0%)
  ... 450 windows processed (51.6 Mbp, 38.2%)
  ... 500 windows processed (57.3 Mbp, 42.4%)
  ... 550 windows processed (63.1 Mbp, 46.7%)
  ... 600 windows processed (68.8 Mbp, 50.9%)
  ... 650 windows processed (74.5 Mbp, 55.2%)
  ... 700 windows processed (80.3 Mbp, 59.4%)
  ... 750 windows processed (86.0 Mbp, 63.7%)
  ... 800 windows processed (91.8 Mbp, 67.9%)
  ... 850 windows processed (97.5 Mbp, 72.2%)
  ... 900 windows processed (103.2 Mbp, 76.4%)
  ... 950 windows processed (109.0 Mbp, 80.7%)
  ... 1000 windows processed (114.7 Mbp, 84.9%)
  ... 1050 windows processed (120.4 Mbp, 89.1%)
  ... 1100 windows processed (126.2 Mbp, 93.4%)
  ... 1150 windows processed (131.9 Mbp, 97.6%)
  chr11: 1177 windows → 1,054,592 raw bins
  After merging: 53,010 intervals

============================================================
Processing chr12 ...
  Sequence length: 133,275,309 bp
  ... 50 windows processed (5.7 Mbp, 4.3%)
  ... 100 windows processed (11.5 Mbp, 8.6%)
  ... 150 windows processed (17.2 Mbp, 12.9%)
  ... 200 windows processed (22.9 Mbp, 17.2%)
  ... 250 windows processed (28.7 Mbp, 21.5%)
  ... 300 windows processed (34.4 Mbp, 25.8%)
  ... 350 windows processed (40.1 Mbp, 30.1%)
  ... 400 windows processed (45.9 Mbp, 34.4%)
  ... 450 windows processed (51.6 Mbp, 38.7%)
  ... 500 windows processed (57.3 Mbp, 43.0%)
  ... 550 windows processed (63.1 Mbp, 47.3%)
  ... 600 windows processed (68.8 Mbp, 51.6%)
  ... 650 windows processed (74.5 Mbp, 55.9%)
  ... 700 windows processed (80.3 Mbp, 60.2%)
  ... 750 windows processed (86.0 Mbp, 64.5%)
  ... 800 windows processed (91.8 Mbp, 68.8%)
  ... 850 windows processed (97.5 Mbp, 73.1%)
  ... 900 windows processed (103.2 Mbp, 77.4%)
  ... 950 windows processed (109.0 Mbp, 81.8%)
  ... 1000 windows processed (114.7 Mbp, 86.1%)
  ... 1050 windows processed (120.4 Mbp, 90.4%)
  ... 1100 windows processed (126.2 Mbp, 94.7%)
  ... 1150 windows processed (131.9 Mbp, 99.0%)
  chr12: 1161 windows → 1,040,256 raw bins
  After merging: 51,855 intervals

============================================================
Processing chr13 ...
  Sequence length: 114,364,328 bp
  ... 50 windows processed (5.7 Mbp, 5.0%)
  ... 100 windows processed (11.5 Mbp, 10.0%)
  ... 150 windows processed (17.2 Mbp, 15.0%)
  ... 200 windows processed (22.9 Mbp, 20.1%)
  ... 250 windows processed (28.7 Mbp, 25.1%)
  ... 300 windows processed (34.4 Mbp, 30.1%)
  ... 350 windows processed (40.1 Mbp, 35.1%)
  ... 400 windows processed (45.9 Mbp, 40.1%)
  ... 450 windows processed (51.6 Mbp, 45.1%)
  ... 500 windows processed (57.3 Mbp, 50.1%)
  ... 550 windows processed (63.1 Mbp, 55.2%)
  ... 600 windows processed (68.8 Mbp, 60.2%)
  ... 650 windows processed (74.5 Mbp, 65.2%)
  ... 700 windows processed (80.3 Mbp, 70.2%)
  ... 750 windows processed (86.0 Mbp, 75.2%)
  ... 800 windows processed (91.8 Mbp, 80.2%)
  ... 850 windows processed (97.5 Mbp, 85.2%)
  ... 900 windows processed (103.2 Mbp, 90.3%)
  ... 950 windows processed (109.0 Mbp, 95.3%)
  chr13: 996 windows → 892,416 raw bins
  After merging: 30,277 intervals

============================================================
Processing chr14 ...
  Sequence length: 107,043,718 bp
  ... 50 windows processed (5.7 Mbp, 5.4%)
  ... 100 windows processed (11.5 Mbp, 10.7%)
  ... 150 windows processed (17.2 Mbp, 16.1%)
  ... 200 windows processed (22.9 Mbp, 21.4%)
  ... 250 windows processed (28.7 Mbp, 26.8%)
  ... 300 windows processed (34.4 Mbp, 32.1%)
  ... 350 windows processed (40.1 Mbp, 37.5%)
  ... 400 windows processed (45.9 Mbp, 42.9%)
  ... 450 windows processed (51.6 Mbp, 48.2%)
  ... 500 windows processed (57.3 Mbp, 53.6%)
  ... 550 windows processed (63.1 Mbp, 58.9%)
  ... 600 windows processed (68.8 Mbp, 64.3%)
  ... 650 windows processed (74.5 Mbp, 69.6%)
  ... 700 windows processed (80.3 Mbp, 75.0%)
  ... 750 windows processed (86.0 Mbp, 80.4%)
  ... 800 windows processed (91.8 Mbp, 85.7%)
  ... 850 windows processed (97.5 Mbp, 91.1%)
  ... 900 windows processed (103.2 Mbp, 96.4%)
  chr14: 932 windows → 835,072 raw bins
  After merging: 34,322 intervals

============================================================
Processing chr15 ...
  Sequence length: 101,991,189 bp
  ... 50 windows processed (5.7 Mbp, 5.6%)
  ... 100 windows processed (11.5 Mbp, 11.2%)
  ... 150 windows processed (17.2 Mbp, 16.9%)
  ... 200 windows processed (22.9 Mbp, 22.5%)
  ... 250 windows processed (28.7 Mbp, 28.1%)
  ... 300 windows processed (34.4 Mbp, 33.7%)
  ... 350 windows processed (40.1 Mbp, 39.4%)
  ... 400 windows processed (45.9 Mbp, 45.0%)
  ... 450 windows processed (51.6 Mbp, 50.6%)
  ... 500 windows processed (57.3 Mbp, 56.2%)
  ... 550 windows processed (63.1 Mbp, 61.8%)
  ... 600 windows processed (68.8 Mbp, 67.5%)
  ... 650 windows processed (74.5 Mbp, 73.1%)
  ... 700 windows processed (80.3 Mbp, 78.7%)
  ... 750 windows processed (86.0 Mbp, 84.3%)
  ... 800 windows processed (91.8 Mbp, 90.0%)
  ... 850 windows processed (97.5 Mbp, 95.6%)
  chr15: 888 windows → 795,648 raw bins
  After merging: 37,451 intervals

============================================================
Processing chr16 ...
  Sequence length: 90,338,345 bp
  ... 50 windows processed (5.7 Mbp, 6.3%)
  ... 100 windows processed (11.5 Mbp, 12.7%)
  ... 150 windows processed (17.2 Mbp, 19.0%)
  ... 200 windows processed (22.9 Mbp, 25.4%)
  ... 250 windows processed (28.7 Mbp, 31.7%)
  ... 300 windows processed (34.4 Mbp, 38.1%)
  ... 350 windows processed (40.1 Mbp, 44.4%)
  ... 400 windows processed (45.9 Mbp, 50.8%)
  ... 450 windows processed (51.6 Mbp, 57.1%)
  ... 500 windows processed (57.3 Mbp, 63.5%)
  ... 550 windows processed (63.1 Mbp, 69.8%)
  ... 600 windows processed (68.8 Mbp, 76.2%)
  ... 650 windows processed (74.5 Mbp, 82.5%)
  ... 700 windows processed (80.3 Mbp, 88.9%)
  ... 750 windows processed (86.0 Mbp, 95.2%)
  chr16: 786 windows → 704,256 raw bins
  After merging: 39,458 intervals

============================================================
Processing chr17 ...
  Sequence length: 83,257,441 bp
  ... 50 windows processed (5.7 Mbp, 6.9%)
  ... 100 windows processed (11.5 Mbp, 13.8%)
  ... 150 windows processed (17.2 Mbp, 20.7%)
  ... 200 windows processed (22.9 Mbp, 27.6%)
  ... 250 windows processed (28.7 Mbp, 34.4%)
  ... 300 windows processed (34.4 Mbp, 41.3%)
  ... 350 windows processed (40.1 Mbp, 48.2%)
  ... 400 windows processed (45.9 Mbp, 55.1%)
  ... 450 windows processed (51.6 Mbp, 62.0%)
  ... 500 windows processed (57.3 Mbp, 68.9%)
  ... 550 windows processed (63.1 Mbp, 75.8%)
  ... 600 windows processed (68.8 Mbp, 82.7%)
  ... 650 windows processed (74.5 Mbp, 89.5%)
  ... 700 windows processed (80.3 Mbp, 96.4%)
  chr17: 725 windows → 649,600 raw bins
  After merging: 44,810 intervals

============================================================
Processing chr18 ...
  Sequence length: 80,373,285 bp
  ... 50 windows processed (5.7 Mbp, 7.1%)
  ... 100 windows processed (11.5 Mbp, 14.3%)
  ... 150 windows processed (17.2 Mbp, 21.4%)
  ... 200 windows processed (22.9 Mbp, 28.5%)
  ... 250 windows processed (28.7 Mbp, 35.7%)
  ... 300 windows processed (34.4 Mbp, 42.8%)
  ... 350 windows processed (40.1 Mbp, 49.9%)
  ... 400 windows processed (45.9 Mbp, 57.1%)
  ... 450 windows processed (51.6 Mbp, 64.2%)
  ... 500 windows processed (57.3 Mbp, 71.3%)
  ... 550 windows processed (63.1 Mbp, 78.5%)
  ... 600 windows processed (68.8 Mbp, 85.6%)
  ... 650 windows processed (74.5 Mbp, 92.8%)
  ... 700 windows processed (80.3 Mbp, 99.9%)
  chr18: 700 windows → 627,200 raw bins
  After merging: 24,957 intervals

============================================================
Processing chr19 ...
  Sequence length: 58,617,616 bp
  ... 50 windows processed (5.7 Mbp, 9.8%)
  ... 100 windows processed (11.5 Mbp, 19.6%)
  ... 150 windows processed (17.2 Mbp, 29.3%)
  ... 200 windows processed (22.9 Mbp, 39.1%)
  ... 250 windows processed (28.7 Mbp, 48.9%)
  ... 300 windows processed (34.4 Mbp, 58.7%)
  ... 350 windows processed (40.1 Mbp, 68.5%)
  ... 400 windows processed (45.9 Mbp, 78.3%)
  ... 450 windows processed (51.6 Mbp, 88.0%)
  ... 500 windows processed (57.3 Mbp, 97.8%)
  chr19: 510 windows → 456,960 raw bins
  After merging: 40,159 intervals

============================================================
Processing chr20 ...
  Sequence length: 64,444,167 bp
  ... 50 windows processed (5.7 Mbp, 8.9%)
  ... 100 windows processed (11.5 Mbp, 17.8%)
  ... 150 windows processed (17.2 Mbp, 26.7%)
  ... 200 windows processed (22.9 Mbp, 35.6%)
  ... 250 windows processed (28.7 Mbp, 44.5%)
  ... 300 windows processed (34.4 Mbp, 53.4%)
  ... 350 windows processed (40.1 Mbp, 62.3%)
  ... 400 windows processed (45.9 Mbp, 71.2%)
  ... 450 windows processed (51.6 Mbp, 80.1%)
  ... 500 windows processed (57.3 Mbp, 89.0%)
  ... 550 windows processed (63.1 Mbp, 97.9%)
  chr20: 561 windows → 502,656 raw bins
  After merging: 29,562 intervals

============================================================
Processing chr21 ...
  Sequence length: 46,709,983 bp
  ... 50 windows processed (5.7 Mbp, 12.3%)
  ... 100 windows processed (11.5 Mbp, 24.6%)
  ... 150 windows processed (17.2 Mbp, 36.8%)
  ... 200 windows processed (22.9 Mbp, 49.1%)
  ... 250 windows processed (28.7 Mbp, 61.4%)
  ... 300 windows processed (34.4 Mbp, 73.7%)
  ... 350 windows processed (40.1 Mbp, 85.9%)
  ... 400 windows processed (45.9 Mbp, 98.2%)
  chr21: 406 windows → 363,776 raw bins
  After merging: 14,801 intervals

============================================================
Processing chr22 ...
  Sequence length: 50,818,468 bp
  ... 50 windows processed (5.7 Mbp, 11.3%)
  ... 100 windows processed (11.5 Mbp, 22.6%)
  ... 150 windows processed (17.2 Mbp, 33.9%)
  ... 200 windows processed (22.9 Mbp, 45.1%)
  ... 250 windows processed (28.7 Mbp, 56.4%)
  ... 300 windows processed (34.4 Mbp, 67.7%)
  ... 350 windows processed (40.1 Mbp, 79.0%)
  ... 400 windows processed (45.9 Mbp, 90.3%)
  chr22: 442 windows → 396,032 raw bins
  After merging: 20,777 intervals

============================================================
Processing chrX ...
  Sequence length: 156,040,895 bp
  ... 50 windows processed (5.7 Mbp, 3.7%)
  ... 100 windows processed (11.5 Mbp, 7.3%)
  ... 150 windows processed (17.2 Mbp, 11.0%)
  ... 200 windows processed (22.9 Mbp, 14.7%)
  ... 250 windows processed (28.7 Mbp, 18.4%)
  ... 300 windows processed (34.4 Mbp, 22.0%)
  ... 350 windows processed (40.1 Mbp, 25.7%)
  ... 400 windows processed (45.9 Mbp, 29.4%)
  ... 450 windows processed (51.6 Mbp, 33.1%)
  ... 500 windows processed (57.3 Mbp, 36.7%)
  ... 550 windows processed (63.1 Mbp, 40.4%)
  ... 600 windows processed (68.8 Mbp, 44.1%)
  ... 650 windows processed (74.5 Mbp, 47.8%)
  ... 700 windows processed (80.3 Mbp, 51.4%)
  ... 750 windows processed (86.0 Mbp, 55.1%)
  ... 800 windows processed (91.8 Mbp, 58.8%)
  ... 850 windows processed (97.5 Mbp, 62.5%)
  ... 900 windows processed (103.2 Mbp, 66.1%)
  ... 950 windows processed (109.0 Mbp, 69.8%)
  ... 1000 windows processed (114.7 Mbp, 73.5%)
  ... 1050 windows processed (120.4 Mbp, 77.2%)
  ... 1100 windows processed (126.2 Mbp, 80.8%)
  ... 1150 windows processed (131.9 Mbp, 84.5%)
  ... 1200 windows processed (137.6 Mbp, 88.2%)
  ... 1250 windows processed (143.4 Mbp, 91.9%)
  ... 1300 windows processed (149.1 Mbp, 95.5%)
  ... 1350 windows processed (154.8 Mbp, 99.2%)
  chrX: 1359 windows → 1,217,664 raw bins
  After merging: 55,098 intervals

============================================================
Processing chrY ...
  Sequence length: 57,227,415 bp
  ... 50 windows processed (5.7 Mbp, 10.0%)
  ... 100 windows processed (11.5 Mbp, 20.0%)
  ... 150 windows processed (17.2 Mbp, 30.1%)
  ... 200 windows processed (22.9 Mbp, 40.1%)
  ... 250 windows processed (28.7 Mbp, 50.1%)
  ... 300 windows processed (34.4 Mbp, 60.1%)
  ... 350 windows processed (40.1 Mbp, 70.1%)
  ... 400 windows processed (45.9 Mbp, 80.2%)
  ... 450 windows processed (51.6 Mbp, 90.2%)
  chrY: 498 windows → 446,208 raw bins
  After merging: 8,881 intervals

Writing 1,121,649 intervals to /u/home/a/aparikh/enformer/playground/predictions_IHECRE00001475_all_chromosomes.bed.gz ...
Done.

============================================================
SUMMARY
============================================================
Total intervals: 1,121,649
Output: /u/home/a/aparikh/enformer/playground/predictions_IHECRE00001475_all_chromosomes.bed.gz
 
Job 14381999 ended on:  g8
End time:  Mon Aug 17 12:42:57 PDT 2026
 

Job 14362620 started on:  g8
Start time:  Sun Aug 16 11:17:12 PDT 2026
 
Python location:
/u/home/a/aparikh/.conda/envs/luke/bin/python
Python 3.10.18
Checking GPU
Sun Aug 16 11:17:14 2026       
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
Chromosomes to process: ['chr22']
Genome directory: /u/home/a/aparikh/enformer/sample/human_genome
Loading model from /u/home/a/aparikh/enformer/playground/checkpoints_IHECRE00001475/enformer_IHECRE00001475.pt ...
  Model loaded successfully.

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

Writing 20,777 intervals to /u/home/a/aparikh/enformer/playground/predictions_IHECRE00001475_chr22.bed.gz ...
Done.

============================================================
SUMMARY
============================================================
Total intervals: 20,777
Output: /u/home/a/aparikh/enformer/playground/predictions_IHECRE00001475_chr22.bed.gz
 
Job 14362620 ended on:  g8
End time:  Sun Aug 16 11:21:26 PDT 2026
 

# CPformer

Official PyTorch implementation of **CPformer**, a cross-patch transformer for long-term multivariate time series forecasting.

> **Paper:** _TODO: title and link_

## Introduction

Time series often exhibit complex temporal patterns at multiple resolutions, ranging from short-term local variations to long-term trends and periodic dependencies. Although patch-based Transformer models have demonstrated strong performance in time series forecasting, existing approaches that rely on a single patch size or independently model temporal dependencies at multiple patch scales may fail to fully exploit the interactions among temporal patterns across different resolutions. To address this limitation, we propose CPformer, a Multi-Scale Cross-Patch Transformer for time series forecasting. CPformer represents the input sequence using multiple patch scales and introduces a Cross-Patch Attention mechanism that models intra-scale dependencies among patches at the same temporal resolution and inter-scale dependencies across different temporal resolutions. Experiments on nine benchmark datasets show that CPformer achieves superior forecasting performance compared to baselines, while also achieving lower computational cost. These results indicate that structured cross-patch interactions provide an effective approach to multi-scale time series forecasting


## Getting started

### 1. Install the dependencies

```bash
pip install -r requirements.txt
```

The code was developed with Python 3.10 and PyTorch 2.0.

### 2. Get the data

The benchmark datasets are available from [Google Drive](https://drive.google.com/file/d/1CC4ZrUD4EKncndzgy5PSTzOPSqcuyqqj/view?usp=sharing) or [Tsinghua Cloud](https://cloud.tsinghua.edu.cn/f/b8f4a78a39874ac9893e/?dl=1). Place the files like this:

```
data/datasets/
├── ETT-data/        ETTh1.csv  ETTh2.csv  ETTm1.csv  ETTm2.csv
├── electricity/     electricity.csv
├── exchange_rate/   exchange_rate.csv
├── illness/         national_illness.csv
├── traffic/         traffic.csv
└── weather/         weather.csv
```

### 3. Train and evaluate

Each script trains and tests one dataset on all of its forecast horizons (96, 192, 336 and 720; 24, 36, 48 and 60 for ILI):

```bash
bash scripts/ETTh1.sh
bash scripts/ETTh2.sh
bash scripts/ETTm1.sh
bash scripts/ETTm2.sh
bash scripts/electricity.sh
bash scripts/Exchange_Rate.sh
bash scripts/traffic.sh
bash scripts/WTH.sh
bash scripts/ILI.sh
```

These scripts run the studies and summarize the results:

```bash
bash scripts/ablation.sh ETTh1 96 192 336 720     # all variants on one dataset
python scripts/ablation_table.py --data ETTh1

bash scripts/sensitivity.sh ps ETTh1              # sweeps: seq_len, lw, stride, ps, d_model, depth, lr, all
python scripts/sensitivity_table.py --data ETTh1

EFFICIENCY=1 bash scripts/ablation.sh ETTh1 96    # parameters, FLOPs, latency and memory
python scripts/efficiency.py --table --data ETTh1

python scripts/case_study.py --data ETTh1 --pred_len 336   # forecast plots per variant
python scripts/plot_seq_len.py --data ETTh1                # error against input length
```

## Citation

_TODO: add the BibTeX entry once the paper is available._

## Acknowledgements

This code builds on [Dozerformer](https://github.com/GRYGY1215/Dozerformer) ([paper](https://www.nature.com/articles/s41598-024-66886-1)). We also thank the authors of the following repositories:
[PatchTST](https://github.com/yuqinie98/PatchTST),
[Time-Series-Library](https://github.com/thuml/Time-Series-Library),
[Informer](https://github.com/zhouhaoyi/Informer2020),
[Crossformer](https://github.com/Thinklab-SJTU/Crossformer),
[MICN](https://github.com/wanghq21/MICN) and
[SCINet](https://github.com/cure-lab/SCINet).


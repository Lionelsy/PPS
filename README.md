# PPS: Partial Points Segmenter

Official implementation of:
"Partial Points Segmenter: A Unified Framework for Partially Category-Supervised Point Cloud Segmentation" (Under Review)

## Overview

Partial Points Segmenter (PPS) is a unified framework for **partially category-supervised point cloud semantic segmentation**, a practical setting where annotations are available only for user-relevant object categories while the remaining classes remain unlabeled or grouped as *others*. Unlike conventional fully or weakly supervised segmentation methods that assume coverage over the entire class space, PPS explicitly addresses the representation ambiguity, class imbalance, and prototype collapse induced by incomplete supervision. The framework replaces standard linear classifiers with dynamically updated foreground-aware class prototypes and introduces a multi-objective optimization strategy that combines prototype contrastive learning, dispersion regularization, and adaptive foreground-focused loss.

### PPS Framework
<p align="center">
  <img src="assets/model.jpg" width="85%">
</p>

### Problem Setting
<p align="center">
  <img src="assets/set.png" width="80%">
</p>



## Installation

- Python 3.10  
- CUDA 11.7  
- PyTorch 1.13.1 (+cu117)

```bash
conda create -n pps python=3.10 -y
conda activate pps

pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117

pip install -r requirements.txt

# Common utilities (if missing)
pip install ninja tqdm matplotlib scipy plyfile termcolor timm einops addict tensorboard tensorboardx sharedarray
pip install ftfy regex nni==2.10.1
pip install open3d==0.17

# Optional version pins for stability
pip install numpy==1.26.0
pip install yapf==0.32.0

# PyG (optional; binary compatibility is sensitive)
# If this fails, please install PyG following the official wheel instructions for your PyTorch+CUDA setup.
conda install pytorch-scatter pytorch-sparse pytorch-cluster -c pyg -y
pip install torch-geometric

# spconv (CUDA 11.7)
pip install spconv-cu117

# Build pointops
cd libs/pointops
python setup.py install
```

## Dataset

Download the three datasets:

- [WHU-Urban 3D](https://whu3d.com/), only mls-w data are used in this work;

- [Campus3D](https://3d.nus.app/showcase/)

- [ZAHA](https://tum2t.win/datasets/pc-mls)


## Quick Start

### Training

```bash
python tools/train.py --config configs/urban3dmls/part-semseg-ptv3-pps.py
````

### Evaluation

```bash
python tools/test.py --config-file exp/urban3dmls/part-semseg-ptv3-pps/config.py
```

### Model Zoo

| Model      | exp                                                                        | log                                                                                  | weight                                                                                          |
| ---------- | -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------- |
| PTv3       | [Link](https://huggingface.co/Lionelsy/PPS/tree/main/part-semseg-ptv3)     | [Link](https://huggingface.co/Lionelsy/PPS/blob/main/part-semseg-ptv3/train.log)     | [Link](https://huggingface.co/Lionelsy/PPS/blob/main/part-semseg-ptv3/model/model_best.pth)     |
| PTv3 + PPS | [Link](https://huggingface.co/Lionelsy/PPS/tree/main/part-semseg-ptv3-pps) | [Link](https://huggingface.co/Lionelsy/PPS/blob/main/part-semseg-ptv3-pps/train.log) | [Link](https://huggingface.co/Lionelsy/PPS/blob/main/part-semseg-ptv3-pps/model/model_best.pth) |


## News
- [2026.01] Code released


## Acknowledgements

This repository builds upon the excellent open-source project [**Pointcept**](https://github.com/Pointcept/Pointcept). 

## Citation

(Under Review)


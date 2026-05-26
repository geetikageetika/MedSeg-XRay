# MedSeg-XRay 🫁
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-1.9+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

MedSeg-XRay is a deep learning system for lung segmentation and multi-label pathology detection on chest X-Ray (CXR) scans. 

## Pipeline Architecture
- **Lung Segmentation**: U-Net / Attention U-Net
- **Pathology Classification**: DenseNet-121 (for pneumonia, lung opacity, effusion, cardiomegaly, etc.)
- **Explainability**: Grad-CAM heatmap visualization to verify model decisions.

## Metrics
- **Mean Dice Coefficient**: 94.8%
- **Mean ROC AUC (Pathologies)**: 0.812

## Quick Start
```bash
python data/download_chestxray.py
python training/train_segmentation.py
python grad_cam/visualize.py
```

## License
MIT License
Copyright (c) 2026 Dr. Geetika Srivastava
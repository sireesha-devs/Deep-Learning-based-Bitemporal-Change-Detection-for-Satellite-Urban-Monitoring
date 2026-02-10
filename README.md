# Satellite Urban Monitoring: Bitemporal Change Detection 🛰️

![AI Status](https://img.shields.io/badge/Model-Siamese--UNet-blue)
![GPU Optimization](https://img.shields.io/badge/VRAM-6GB--Optimized-green)
![Final Loss](https://img.shields.io/badge/Val--Loss-0.0877-success)

## 📌 Project Overview
Automated change detection in bitemporal satellite imagery is critical for urban planning and disaster response. This project implements a **Siamese U-Net** to detect structural urban growth (new buildings) between two time periods using the LEVIR-CD dataset.

## 🧠 Technical Highlights
- **Siamese Architecture**: Dual-encoder setup with shared weights to extract consistent features from multi-temporal pairs.
- **Hardware Optimization**: Implemented **Mixed Precision (AMP)** and **Gradient Accumulation** to train high-resolution (1024x1024) tiles on a consumer-grade 6GB RTX 4050.
- **Robustness**: The model successfully ignores "spectral noise" such as seasonal vegetation changes and varying sun angles, focusing purely on structural development.

## 📊 Results (Epoch 10)
| Pre-Construction (Time 1) | Post-Construction (Time 2) | AI-Detected Growth (Overlay) |
| :---: | :---: | :---: |
| ![T1](./assets/final_report_viz.png) |

> *Note: The red overlay represents the model's high-confidence prediction of new building footprints.*

## 🛠️ Tech Stack
- **Framework**: PyTorch
- **Optimization**: Torch AMP (Automatic Mixed Precision)
- **Visualization**: Matplotlib, OpenCV, PIL

## 📂 Repository Structure
- `src/`: Core logic (Dataset, Model, Training, Visualization)
- `assets/`: Result images and architectural diagrams
- `requirements.txt`: Environment dependencies
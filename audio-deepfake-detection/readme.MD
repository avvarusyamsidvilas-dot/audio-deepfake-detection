# Audio Deepfake Detection Using Neural Networks

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

## 📌 Project Overview
This repository contains a high-performance deep learning system designed to distinguish between genuine human speech and AI-generated (spoofed) audio. Using the **ASVspoof 2019** dataset, the project implements optimized **Neural Network** architectures to achieve state-of-the-art classification accuracy.

## 🚀 Key Features
*   **Feature Extraction:** Utilized pre-trained **WavLM (Microsoft)** models to extract 768-dimensional utterance-level embeddings.
*   **Architectures:** Implementation of custom Multi-Layer Perceptron (MLP) models including:
    *   Single Hidden Layer Networks (64 to 1024 neurons).
    *   Double Hidden Layer Networks for complex feature mapping.
*   **Optimization:** Integration of **Early Stopping**, Adam Optimizer, and deep-copy weight restoration.
*   **Visualization:** Dimensionality reduction using **PCA** to analyze decision boundaries and feature clusters.

## 📊 Performance Results
The best-performing model (128-neuron single hidden layer) achieved the following results on unseen test data:

| Metric | Score |
| --- | --- |
| **Accuracy** | **99.56%** |
| **Precision** | **0.99** |
| **Recall** | **1.00** |
| **F1-Score** | **1.00** |

## 🛠️ Tech Stack
*   **Programming:** Python
*   **Deep Learning:** PyTorch
*   **Audio Processing:** Librosa, Audio Transformers (Hugging Face)
*   **Machine Learning:** Scikit-learn (Preprocessing, Metrics, PCA)
*   **Data Handling:** NumPy, Pandas
*   **Visualization:** Matplotlib, Seaborn

## 📂 Project Structure
```text
├── wavlm_Embeddings_extraction.ipynb # Extracting features from raw audio
├── NN_model_main.ipynb               # Core Neural Network implementation
├── nns_outputs_out.txt               # Execution logs and benchmark results
├── plots/                            # Accuracy, Loss, and PCA visualizations
└── README.md                         # Project documentation

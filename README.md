# MM-CTR Challenge — Multimodal Click-Through Rate Prediction

A deep learning solution to the **MicroLens-1M Multimodal Click-Through Rate (MM-CTR) Challenge**, focusing on multimodal representation learning and user behavior modeling for video recommendation.

The project addresses the two tasks of the competition, exploring how multimodal item representations and historical user interactions can be leveraged to predict whether a user will interact with a recommended video.

<p align="center">
  <a href="https://erel-mir.github.io/challenge/mmctr-track2/">
    <img src="https://img.shields.io/badge/Challenge-MM--CTR-blue?style=for-the-badge" />
  </a>
  <a href="https://www.codabench.org/competitions/5372/">
    <img src="https://img.shields.io/badge/Competition-Codabench-orange?style=for-the-badge" />
  </a>
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge&logo=pytorch" />
  <img src="https://img.shields.io/badge/Task-Multimodal%20CTR-purple?style=for-the-badge" />
</p>

---

## 1. Challenge Overview

The MM-CTR challenge focuses on **Click-Through Rate (CTR) prediction** in short-video recommendation systems.

Given historical user interactions and multimodal video information, the objective is to estimate the probability that a user will interact with a particular video.

The competition is based on the **MicroLens-1M dataset**, which provides user interaction histories and multimodal video information.

The project explores two complementary approaches:

- **Task 1 — Multimodal Representation Learning:** Learning compact 128-dimensional item representations by combining textual and visual information.
- **Task 2 — Multimodal CTR Prediction:** Predicting user-video interaction probabilities using a neural network that models user behavior and historical interactions.

### Competition Resources

| Resource | Link |
|---|---|
| Challenge Description | [MM-CTR Challenge](https://erel-mir.github.io/challenge/mmctr-track2/) |
| Competition Platform | [Codabench](https://www.codabench.org/competitions/5372/) |
| Dataset | MicroLens-1M |
| Evaluation Metric | AUC |
| Deep Learning Framework | PyTorch |

---

## 2. Project Objectives

The main objectives of this project are:

1. Explore multimodal information from short videos, including textual and visual representations.
2. Learn compact item embeddings that preserve semantic information.
3. Model historical user interactions to capture user preferences.
4. Develop an end-to-end neural CTR prediction architecture.
5. Evaluate the effectiveness of multimodal representations for recommendation.
6. Compare the proposed approaches using the competition's evaluation methodology.

---

## 3. Methodology

### Task 1 — Multimodal Item Representation Learning

The first task focuses on learning compact representations of video items using multimodal information.

The approach combines two types of pretrained representations:

- **BERT embeddings:** Capture semantic information from textual video features.
- **CLIP embeddings:** Capture visual and semantic information from video images.

The representations are standardized and combined before dimensionality reduction.

#### Representation Pipeline

```text
       Textual Features          Visual Features
              |                        |
              v                        v
         BERT Encoder             CLIP Encoder
              |                        |
              v                        v
        Text Embeddings           Image Embeddings
              |                        |
              +-----------+------------+
                          |
                          v
                 Feature Standardization
                          |
                          v
                  Multimodal Fusion
                          |
                          v
                    PCA Reduction
                          |
                          v
                 128-D Item Embeddings
                 

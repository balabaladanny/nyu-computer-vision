# Project 3: Penalty Kick Prediction

## Questions 1-3: [`Q1-Q3.ipynb`](Q1-Q3.ipynb)

| Q | Task | Method |
|---|---|---|
| 1 | Show what CNNs look at | Feature maps and Grad-CAM for ResNet50 and DenseNet121 |
| 2 | Measure car speed on a highway, in pixels per second | YOLO segmentation, BoT-SORT tracking, RAFT optical flow |
| 3 | Track a person and a dog through occlusions | YOLO + BoT-SORT with camera-motion compensation and track stitching |

## Question 4: penalty kick prediction (Kaggle)

Each clip shows a penalty and ends just before the foot meets the ball. The task is to predict where the kicker shoots and where the goalkeeper goes (left, middle or right).

1. **Find the players:** YOLO pose detection, then a small model that picks the kicker and the goalkeeper.
2. **Rebuild the bodies in 3D** with SAM 3D Body, and rotate them so that the goal is always in the same direction. This was the most useful step.
3. **Train many models:** CatBoost on the body geometry, GRUs on skeletons, and fine-tuned video models.
4. **Stack** 74 models with a logistic regression.

All models are validated on source videos they have not seen. A random split would overestimate the accuracy by 5 to 8 points.

| Model (5-fold validation, 1,300 clips) | Kick | Goalkeeper | Score |
|---|---|---|---|
| Fine-tuned video models (VideoMAE), best of each column | 0.60 | 0.87 | 0.67 |
| 2D skeleton geometry + CatBoost | 0.65 | 0.86 | 0.71 |
| 3D body geometry + CatBoost | 0.698 | 0.856 | 0.745 |
| **Final stack of 74 models** | **0.719** | **0.888** | **0.770** |

Score = 0.7 x kick + 0.3 x goalkeeper.

![Results](figures/results.jpg)

**Public leaderboard: 0.784.** Always guessing the natural side of the kicker's foot scores 0.52 in validation. Details are in the [report](q4_penalty_kick/report.pdf).

## Files

- `q4_penalty_kick/q4_full_pipeline.ipynb`: the full pipeline in one notebook
- `q4_penalty_kick/build_q4.py`: generates the separate Kaggle notebook for each stage

The pipeline runs on Kaggle with the competition data attached and a GPU. The SAM 3D Body weights need a Hugging Face account with access, saved as the Kaggle secret `HF_TOKEN`.

# Project 4: NYCGuessr

## Questions 1-3: [`Q1-Q3.ipynb`](Q1-Q3.ipynb)

| Q | Task | Method |
|---|---|---|
| 1 | Fill in the hidden parts of an image | Pretrained Masked Autoencoder (MAE ViT-L/16) |
| 2 | Remove noise from images | Own patch-attention filter, similar to non-local means |
| 3 | Find a reference object in a scene, or say that it is absent | DINOv2 attention maps and patch-feature matching |

## Question 4: NYCGuessr (Kaggle)

Each location has four street-view photos (north, east, south, west). The task is to predict the borough and the GPS position. There are 11,864 training locations and 7,908 test locations.

1. **Fine-tune** DINOv2 ViT-L and StreetCLIP ViT-L on the four views together. The models predict a map cell, the borough and the position.
2. **Add a contrastive loss** so that nearby places get similar feature vectors.
3. **Retrieve** the most similar training locations with those vectors.
4. **Combine** the cell predictions and the retrieval over 27 models.

| Submission | Public score |
|---|---|
| Best single model | 0.519 |
| 4 models with retrieval | 0.599 |
| 12 models | 0.676 |
| **27 models (final)** | **0.687** |

![Results](figures/results.jpg)

Nearby locations usually show different streets, so matching the same building does not work here. The models have to learn what each neighbourhood looks like. Details are in the [report](q4_nycguessr/report.pdf).

## Files

- `q4_nycguessr/Project4_handin.ipynb`: start here; method, training code and the final fusion
- `q4_nycguessr/p4_ft.py`: trains one model
- `q4_nycguessr/build_p4.py`: generates the Kaggle and Colab notebooks
- `q4_nycguessr/hpc/`: scripts for training on the NYU cluster

The final fusion takes about 7 minutes on a Kaggle CPU, but it needs the competition data and the saved outputs of the 27 models. Training one model takes about 3.3 hours on an A100.

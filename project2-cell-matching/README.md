# Project 2: Cell Matching

## Questions 1-4: [`Q1-Q4.ipynb`](Q1-Q4.ipynb)

| Q | Task | Method |
|---|---|---|
| 1 | Find the two edges of a runway | Saturation threshold, Sobel edge points, RANSAC line fit |
| 2 | Replace a book cover in a photo | SIFT + RANSAC homography, boundary refinement, warping |
| 3 | Build a panorama | SIFT matches, rotation bundle adjustment, spherical projection, blending |
| 4 | Cut out an object from a few clicks | Colour and texture Gaussian mixtures with graph cut |

## Question 5: cell matching (Kaggle)

Each region has two images of the same mouse brain: one taken in the living animal (in vivo) and one of a brain slice (ex vivo). The task is to outline the cells in both images and to list which cells are the same neuron. Only a small share of the cells appears in both images, so matching is the hard part.

1. **Segment** both images with Cellpose-SAM, fine-tuned separately for each image type.
2. **Register** the two images with an affine map, using ten methods that differ in masks and search strategy.
3. **Combine** the methods that agree and refit one map from all of their matches.
4. **Repair** weak regions with links between neighbouring slices of the same mouse.
5. **Match** cells that are mutual nearest neighbours under the final map.

![Registration](figures/registration.jpg)
![Segmentation](figures/segmentation.jpg)

**Public leaderboard: 0.534** (host baseline 0.426). Details are in the [report](q5_cell_matching/report.pdf).

## Run

```bash
cd q5_cell_matching
pip install -r requirements.txt
bash reproduce.sh
```

`reproduce.sh` needs two things that are not in this repository:

- the Kaggle data in `data/`
- the segmentation outputs in `cache/` (194 MB)

With both in place it rebuilds the submitted file, `expected_submission.csv`, in about 25 minutes on a laptop CPU. The notebooks in `segmentation/` retrain the models, but GPU training is not exactly repeatable, so new masks will give a slightly different result.

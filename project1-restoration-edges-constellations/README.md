# Project 1: Restoration, Edges and Constellations

Classical computer vision only: no training and no pretrained models.

## Questions 1-4: [`Q1-Q4.ipynb`](Q1-Q4.ipynb)

| Q | Task | Method |
|---|---|---|
| 1 | Recover the colours of a distorted nebula image from its RGB histograms | Per-channel histogram matching with a count-weighted refinement |
| 2 | Rebuild one clean image from five degraded observations | Tone-curve, noise and blur estimation, then Wiener fusion in the frequency domain |
| 3 | Binary edge map of a noisy Voyager image | Median cleaning, Gaussian derivatives, non-maximum suppression and hysteresis, all written in plain NumPy |
| 4 | Find small image patches in a 6000 x 3000 Milky Way panorama | SIFT + RANSAC to estimate the distortion, then normalised cross-correlation |

![Colour recovery](figures/q1_color_recovery.jpg)

<img src="figures/q2_reconstruction.jpg" width="48%"> <img src="figures/q3_edges.jpg" width="38%">

`scripts/` holds the same four solutions as Python files.

## Question 5: constellation detection (Kaggle)

Each scene is a 3000 x 3000 sky image with a set of 32 x 32 patches. The task is to decide which patches appear in the image, where they are, and which of 48 constellations the scene shows.

1. **Search:** correlate every patch with the whole image over 36 angles and 4 scales, then refine the best peaks.
2. **Verify:** fit a bounded blur, gain and offset model. This rejects copied and foreign stars.
3. **Decide:** accept a patch with a threshold that adapts to the noise of the scene.
4. **Identify:** fit every constellation drawing to the found stars and keep the best one.

**Public leaderboard: 0.914** (baseline 0.786). Details are in the [report](q5_constellation/report.pdf).

## Run

```bash
cd q5_constellation
pip install -r requirements.txt
python run.py --data ../participant --out submission.csv
```

`--data` is the folder with the Kaggle data. A full run takes one to two hours on 8 cores. `Q5.ipynb` is the same pipeline in one notebook.

A fresh run does not give exactly the submitted file, because the last submissions were built as small changes on top of earlier ones.

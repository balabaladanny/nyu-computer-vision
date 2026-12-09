# NYU Computer Vision Projects

Five projects from CS-GY 6643 Computer Vision (NYU Tandon, Fall 2026) by Chuan-Jhong (Daniel) Li.
Each project has its own folder and README.

| # | Project | Topic | Main tools | Public leaderboard |
|---|---|---|---|---|
| 1 | [Restoration, edges and constellations](project1-restoration-edges-constellations) | Image restoration, edge detection, template matching, finding constellations in sky images | NumPy, OpenCV, SciPy | 0.914 |
| 2 | [Cell matching](project2-cell-matching) | Segmenting neurons and matching them between in-vivo and ex-vivo images | Cellpose-SAM, affine registration, ICP | 0.534 |
| 3 | [Penalty kick prediction](project3-penalty-kick-prediction) | Predicting the kick and goalkeeper direction before the ball is hit | SAM 3D Body, VideoMAE, CatBoost, stacking | 0.784 |
| 4 | [NYCGuessr](project4-nycguessr) | Finding the position of a New York street view from four photos | DINOv2, StreetCLIP, retrieval | 0.687 |
| 5 | [F1 SLAM](project5-f1-slam) | Locating a Formula 1 car on the track from onboard video | DINOv3, GRU, sound-based speed, map matching | 0.911 |

The scores come from five different Kaggle competitions with different metrics, so they cannot be compared with each other.

## Notes

- Datasets, model weights and cached features are not included. Most of them come from the course or from Kaggle.
- The figures inside the notebooks were made smaller so that GitHub can display them. The code and the printed results are unchanged.
- Claude (Anthropic) was used as a coding assistant. The reports of projects 1 to 4 describe how.

# Project 5: F1 SLAM

Given a short onboard video from a Formula 1 car, predict which track it is, where on the lap the clip starts and ends, and the path the car drives. The test set has 10,440 clips and includes three tracks that never appear in the training data (Dutch, Miami and São Paulo).

Score = 0.10 track + 0.25 start + 0.15 distance + 0.50 path, averaged over the tracks.

## Method

**Tracks seen in training**

1. Read the frames with a fine-tuned DINOv3 backbone (DINOv2 was tested too). Only the top of the picture is used, so the model sees the road and not the car.
2. A GRU turns the frames into a position on the lap.
3. Estimate the speed from the engine sound and use it to smooth the positions.

**New tracks**

1. Estimate distance and turning from the video (ResNet-18 + GRU).
2. Find clips from the same lap by matching their sound, and join them into longer drives.
3. Match the shape of each drive to the track maps, then train a second position model on the result.

## Results

| Submission | Public score |
|---|---|
| First full pipeline | 0.869 |
| + sound speed, new tracks from joined drives | 0.892 |
| + self-training and a second decoding step | 0.897 |
| + better odometry for the new tracks | 0.905 |
| + fine-tuned backbones | 0.909 |
| **+ smoother paths and small corrections (final)** | **0.911** |

## Files

| Stage | Files |
|---|---|
| Data preparation | `transcode.py`, `labels.py`, `score.py` |
| Image features and fine-tuning | `features.py`, `ftw.py`, `featw.py` |
| Position on seen tracks | `loc_head.py`, `redecode.py`, `resmooth.py` |
| Speed from sound | `audio_speed.py` |
| Odometry for new tracks | `odo_cache.py`, `odo_train.py`, `odo_test.py` |
| Joining clips and map matching | `stitch.py`, `chain.py`, `locate.py` |
| Final file | `assemble.py`, `y1.sh` |
| Cluster jobs | `hpc/` |

The other scripts are experiments, and many of them did not improve the score. Every script explains its purpose and how to run it at the top of the file.

The heavy stages ran on Kaggle GPUs and the NYU cluster, so some paths point to those machines. The data and the intermediate files are not included, so this folder does not run end to end on its own. One merge script from the cluster, which builds the input of `y1.sh`, is also still missing.

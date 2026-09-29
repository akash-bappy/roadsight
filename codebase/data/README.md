# RoadSight dataset

1416 UAV frames of road junctions over 62 capture sites in three seasons, annotated with
3133 boxes in three classes. Built from Roboflow version 8 on 2026-08-19. Licensed
CC BY 4.0 ([../../LICENSE-DATASET](../../LICENSE-DATASET)).

## Contents

| Path | What |
|---|---|
| `{train,valid,test}/images/` | 960 × 640 JPEG (quality 75), Lanczos-downscaled from 5472 × 3648 DJI Phantom 4 RTK frames |
| `{train,valid,test}/labels/` | YOLO format, one `class cx cy w h` line per box (normalised); an empty file is a background image |
| `data.yaml` | Ultralytics dataset file: split paths and class names |
| `metadata.json` | one record per image: split, season, Roboflow tags, capture site id (`location_id`), altitude, gimbal and flight yaw, capture time, camera model |
| `tags.json` | season and Roboflow tags for every project image, including images outside the splits |

Classes: `0 roundabout`, `1 t_intersection`, `2 x_intersection`. Season (`summer`,
`winter`, `autumn`) is an image-level attribute in `metadata.json`, not a class.

## Splits

| Split | Images | Background | roundabout | t_intersection | x_intersection | Instances |
|---|---|---|---|---|---|---|
| train | 977 | 98 | 264 | 1028 | 909 | 2201 |
| valid | 210 | 20 | 56 | 218 | 191 | 465 |
| test | 229 | 29 | 56 | 218 | 193 | 467 |
| **total** | **1416** | **147** | **376** | **1464** | **1293** | **3133** |

| Season | train | valid | test | total |
|---|---|---|---|---|
| summer | 294 | 63 | 63 | 420 |
| winter | 266 | 57 | 63 | 386 |
| autumn | 417 | 90 | 103 | 610 |

The split is **grouped by capture site**: GPS positions are clustered at a 75 m radius
into 62 sites, and every site lies in exactly one split. Within that constraint it is
stratified on season × foreground/background and on per-class instance counts (seed 42,
target 70:15:15, achieved 69.0:14.8:16.2). 302 images have no recoverable telemetry and
are placed individually; they are outside the site-leakage check. 13 of the 62 sites were
captured in more than one season. `dataset_prepare.py` builds the split and aborts if any
site spans two splits; the method is described in the paper.

## Privacy

Latitude and longitude are not released: `metadata.json` keeps only the site id, and the
JPEGs carry no EXIF or XMP metadata. Do not attempt to re-derive capture locations.

## Rebuilding

Use the files as released to reproduce the paper. `python dataset_prepare.py` rebuilds
`data/` from the Roboflow project (credentials in `.env`, see `../.env.example`) and a
full run re-splits every image, so no reported number would describe the result.
`python dataset_prepare.py --metadata-only` refreshes `metadata.json` without
re-splitting.

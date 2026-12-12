# Dataset folder

SignSense does **not** ship a dataset. You download one, check it, and place it here.

## Required layout

```
dataset/raw/
  A/  img001.jpg  img002.jpg ...
  B/  ...
  ...
  Z/
```

One folder per class; the folder name is the label (case-insensitive, A-Z). JPG, JPEG and PNG only.

## Choosing a dataset (do this check yourself)

Several Kaggle datasets are titled "Indian Sign Language". I could not open Kaggle from the build
environment, so **I have not verified any of them**. Before training, confirm all of these:

1. **It is ISL, not ASL.** ISL fingerspelling uses many *two-handed* letters; ASL is one-handed.
   Open ~10 images per class and compare with a trusted ISL chart (e.g. the ISLRTC alphabet).
2. **Labels match the pictures.** Spot check every letter.
3. **Licence permits academic use** (read the dataset page's licence field and cite it).
4. **Enough diversity:** several people, backgrounds and lighting conditions, not one person's hand
   repeated or augmented copies of the same photo.
5. **Count per class** is reasonably balanced (hundreds per class is comfortable).

Record the dataset name, URL and licence in `docs/dataset.md`. Pass the name to training with
`--dataset-name "<name>"` so it appears in the dashboard.

## Verify

```
python -m training.check_setup
python -c "from src.data.dataset_validation import validate_raw_dataset as v; r=v('dataset/raw'); print(r.class_counts); print(r.warnings)"
```

Missing classes and classes where MediaPipe rarely finds a hand are listed automatically as
unsupported in `results/dataset_summary.json` and on the Home page.

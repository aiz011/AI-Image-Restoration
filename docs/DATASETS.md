# Datasets
Datasets are **never downloaded automatically** (size + licence consent).
Download manually from the official pages and organise as below.

| Dataset | Task | Official page |
|---|---|---|
| SIDD | Smartphone denoising (real noise, paired GT) | https://abdokamel.github.io/sidd/ |
| LOL | Low-light enhancement (paired) | https://daooshee.github.io/BMVC2018website/ |
| BSDS500 | General images (synthetic degradations) | https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html |

## Organisation
```
data/
├── original/       # clean source images
├── noisy/          # SIDD noisy / synthetic noisy
├── low_light/      # LOL low-light inputs
├── ground_truth/   # matching clean references (same filenames)
└── test/           # held-out test images (never used for tuning)
```
For training experiments use disjoint `train/ val/ test/` splits by scene
(not by patch) to avoid data leakage: patches from one image must stay in a
single split. Keep the test split untouched until final evaluation.
Custom uploads are supported in the app at any time.

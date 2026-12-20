# Star, Galaxy or Quasar? Classifying SDSS DR17 objects with machine learning

A random forest that classifies about 100,000 Sloan Digital Sky Survey objects as stars, galaxies or quasars with **98.0% accuracy** and **0.977 macro F1**, plus an experiment on how well this works without spectroscopic redshift.

![Confusion matrix](images/confusion_matrix.png)

## Why this matters
Sky surveys find far more objects than astronomers can study one by one. Telling stars, galaxies and quasars apart is the first step in almost every study that uses survey data, and machine learning makes that sorting fast at survey scale.

## Data
- **Source:** [Stellar Classification Dataset - SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) by fedesoriano on Kaggle (January 2022), built from SDSS Data Release 17. The data file is not included in this repo; download it from Kaggle.
- **Size:** 100,000 objects, 17 features, 1 label: 59,445 galaxies (59.4%), 21,594 stars (21.6%), 18,961 quasars (19.0%).
- **Cleaning:** removed 1 row with a -9999 placeholder magnitude, leaving 99,999 objects.
- **Features used:** u, g, r, i, z magnitudes, four colour indices (u-g, g-r, r-i, i-z) and redshift. Sky position, ID and observation columns were dropped to avoid data leakage.

## Method
1. Exploratory analysis: class balance, redshift by class, a colour-colour diagram
2. Feature engineering: colour indices, as astronomers use them
3. Stratified 80/20 train/test split (79,999 / 20,000 objects) and 5-fold cross-validation
4. Models: majority-class baseline, logistic regression with feature scaling, random forest
5. Class imbalance handled with class weights
6. Feature importance with impurity and permutation importance

## Results
| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline (always "galaxy") | 0.594 | 0.249 |
| Logistic regression | 0.958 | 0.952 |
| Random forest | **0.980** | **0.977** |
| Random forest, photometry only (no redshift) | 0.884 | 0.850 |

5-fold cross-validated macro F1 for the random forest: 0.976 ± 0.002.

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Galaxy | 0.978 | 0.989 | 0.983 |
| Quasar | 0.970 | 0.931 | 0.950 |
| Star | 0.994 | 1.000 | 0.997 |

![Feature importance](images/feature_importance.png)

## Key findings
- **Redshift drives the model.** Shuffling it drops macro F1 by about 0.57, far more than any other feature. This makes physical sense: stars are in our own galaxy with redshift near 0, while quasars are usually the most distant objects.
- **Quasars are the hardest class.** Most errors are quasars labelled as galaxies (260 of 3,792 test quasars). Using class weights raised quasar recall from 93.1% to 94.8%, at a small cost to galaxy recall (98.9% to 98.1%).
- **Without redshift, accuracy falls to 88.4%.** Redshift needs an expensive spectrum, while magnitudes are cheap. A photometry-only model still beats the baseline by a wide margin, but stars and quasars become much harder to tell apart (F1 0.81 each).

## How to run
```bash
pip install -r requirements.txt
# download star_classification.csv from Kaggle into this folder
jupyter notebook sdss_classifier_starter.ipynb
```

## Project structure
```
sdss_classifier_starter.ipynb   main notebook
requirements.txt
outputs/                        model_comparison.csv, summary.json
images/                         plots used in this README
```

## What I learned
- Accuracy alone can mislead on imbalanced data: always guessing "galaxy" already scores 59%, so I report macro F1 too.
- ID and survey bookkeeping columns can leak the answer, so I kept only physical features.
- Scaling belongs inside a pipeline, so the test set never influences training.
- Checking feature importance against the physics is a good test that a model learned something real.

## Next steps
- [ ] Gradient boosting with a hyperparameter search
- [ ] Improve the photometry-only model
- [ ] A small Streamlit demo app
- [ ] Test on fresh objects queried from SDSS SkyServer

## Acknowledgements
Data from the Sloan Digital Sky Survey (SDSS DR17; Abdurro'uf et al. 2022, ApJS, arXiv:2112.02026), via the Kaggle dataset by fedesoriano. See sdss.org for the full SDSS acknowledgement.

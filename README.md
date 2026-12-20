# Star, Galaxy or Quasar? Classifying SDSS DR17 objects with machine learning

> One-line summary: A random forest that classifies 100,000 Sloan Digital Sky Survey objects as stars, galaxies or quasars with [XX.X]% accuracy and [0.XX] macro F1, plus an experiment on how well this works without spectroscopic redshift.

<!-- Put one striking image here, e.g. the confusion matrix or the colour-colour diagram -->
![confusion matrix](images/confusion_matrix.png)

## Why this matters
<!-- 2 or 3 sentences in your own words. Ideas: sky surveys find far more objects than astronomers can take spectra of; telling stars, galaxies and quasars apart is the first step of almost every study; ML makes this fast at survey scale. -->

## Data
- Source: Stellar Classification Dataset - SDSS17 (fedesoriano, Kaggle, January 2022), built from SDSS Data Release 17.
- Size: 100,000 objects, 17 features, 1 label. Classes: about 59% galaxies, 22% stars, 19% quasars.
- Cleaning: removed [N] rows with a -9999 placeholder magnitude.
- Features used: u, g, r, i, z magnitudes, four colour indices (u-g, g-r, r-i, i-z) and redshift. IDs and observation metadata were dropped to avoid data leakage.
- Citation: fedesoriano. (January 2022). Stellar Classification Dataset - SDSS17. Retrieved [date] from Kaggle. SDSS DR17: Abdurro'uf et al. 2022, ApJS (arXiv:2112.02026).

## Method
1. Exploratory analysis (class balance, redshift by class, colour-colour diagram)
2. Feature engineering (colour indices)
3. Stratified 80/20 train/test split, 5-fold cross-validation
4. Models: majority-class baseline, logistic regression (with scaling), random forest[, gradient boosting]
5. Class imbalance handled with class weights
6. Feature importance (impurity and permutation)

## Results
| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority-class baseline | [0.59] | [ ] |
| Logistic regression | [ ] | [ ] |
| Random forest | [ ] | [ ] |
| Random forest, photometry only (no redshift) | [ ] | [ ] |

Key findings (write 3 bullets in your own words):
- [Most important feature and why it makes physical sense]
- [Which classes get confused and why]
- [How much performance drops without redshift, and what that means for photometric surveys]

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
outputs/                        saved model, model_comparison.csv, summary.json
images/                         plots used in this README
```

## What I learned
<!-- 3 or 4 honest bullets: e.g. why accuracy alone misleads on imbalanced data, what data leakage is, scaling inside a pipeline. Recruiters like this section. -->

## Next steps
- [ ] Gradient boosting + hyperparameter search
- [ ] Streamlit demo app
- [ ] Test on fresh objects queried from SDSS SkyServer

## Acknowledgements
Funding for SDSS has been provided by the Alfred P. Sloan Foundation and other partners; see sdss.org.

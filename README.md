# Quasar: classifying stars, galaxies and quasars from SDSS data

My first ML project. I'm into astronomy, so I trained a few models to classify about 100k objects from the Sloan Digital Sky Survey (DR17) as stars, galaxies or quasars. The random forest got **98.0% accuracy** (0.977 macro F1).

![Confusion matrix](images/confusion_matrix.png)

## Data

[SDSS17 stellar classification dataset](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) from Kaggle (fedesoriano, 2022), which comes from SDSS Data Release 17. It's not in this repo, so download `star_classification.csv` from Kaggle if you want to run the notebook.

It's about 59% galaxies, 22% stars and 19% quasars. One row had -9999 as a placeholder magnitude, so I dropped it.

For features I used the 5 magnitudes (u, g, r, i, z), the colours between them (u-g, g-r, r-i, i-z) and redshift. I left out the ID and plate columns since they're survey bookkeeping and could leak information.

## What I did

Explored the data, added the colour features, did a stratified 80/20 split, then compared a dummy baseline, logistic regression and a random forest. Also tried class weights, looked at feature importance, and checked how well it does without redshift.

## Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always guess "galaxy" | 0.594 | 0.249 |
| Logistic regression | 0.958 | 0.952 |
| Random forest | 0.980 | 0.977 |
| Random forest, no redshift | 0.884 | 0.850 |

5-fold CV macro F1 for the random forest was 0.976 ± 0.002.

Per class (random forest): galaxies F1 0.983, quasars 0.950, stars 0.997.

![Feature importance](images/feature_importance.png)

Some things I noticed:

Redshift is doing most of the work. Shuffling it drops macro F1 by about 0.57, way more than anything else, which lines up with stars being at redshift ~0 and quasars usually being really far away.

Quasars are the hardest. Most mistakes are quasars getting labelled as galaxies (260 out of 3,792 in the test set). Class weights pushed quasar recall from 93.1% to 94.8%, with galaxy recall dropping a bit (98.9% to 98.1%).

Without redshift it falls to 88.4% accuracy. That matters because redshift needs a spectrum and most survey objects don't have one. Stars and quasars suffer the most there (F1 around 0.81 each).

## Running it

```bash
pip install -r requirements.txt
jupyter notebook sdss_classifier_starter.ipynb
```

## Next

- try gradient boosting + some hyperparameter tuning
- see if I can get the no-redshift model better
- maybe a small Streamlit app to play with predictions

## Credits

Data from SDSS DR17 (Abdurro'uf et al. 2022, ApJS, arXiv:2112.02026) via the Kaggle dataset by fedesoriano. See sdss.org for the full SDSS acknowledgement.

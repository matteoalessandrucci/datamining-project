# 🎤 Mining Italian Rap

**What do 11,000 Italian rap songs have in common, and can you tell where an artist comes from just by their music and lyrics?**

A data mining project on 104 Italian rap artists: from messy raw data to clustering, explainable classification and time series analysis of the audio itself.

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)

<p align="center">
  <img src="assets/artists-map.png" width="420" alt="Map of Italy showing artists' birthplaces, with regions shaded by number of artists. Lombardy has the most, followed by Campania and Lazio.">
  <br><em>Where the artists were born (those with a known region)</em>
</p>

## Highlights

| Question | Approach | Result |
|---|---|---|
| Which **macro-area** (North / Centre / South) is the artist from? | XGBoost + Random Forest on audio, metadata and TF-IDF words | **67% accuracy** (always guessing "North": 55%) |
| Which of **6 areas** is the artist from? | XGBoost, best of 4 tuned models | 48% accuracy (always guessing "Lombardia": 36%) |
| Is this **Fedez or Fabri Fibra**, from the audio alone? | Learning shapelets on 60 s of audio | **82% accuracy** (always guessing Fibra: 61%) |
| Do songs form natural **groups**? | K-Means, DBSCAN, hierarchical | Only weakly: they vary along a continuum |

## The data

Two raw tables, joined on the artist ID:

- **Tracks**: 11,166 songs × 45 columns, with lyrics, linguistic statistics, swear words, audio descriptors (BPM, RMS, spectral features...), album information and popularity
- **Artists**: 104 artists, with gender, birth date and place, region and career start

After cleaning, **11,086 tracks** remain. The time series part uses a separate set of 447 songs by Fedez and Fabri Fibra.

## The pipeline

Run the notebooks in this order:

| # | Notebook | What it does |
|---|---|---|
| 1 | [data-understanding](data-understanding.ipynb) | Distributions, data quality, correlations |
| 2 | [data-cleaning-artists](data-cleaning-artists.ipynb) | Fixes dates and locations, maps the artists |
| 3 | [data-cleaning-tracks](data-cleaning-tracks.ipynb) | Repairs IDs, languages, dates and outliers, drops redundant features, merges the tables |
| 4 | [feature-engeneering](feature-engeneering.ipynb) | Relative popularity, per-artist z-scores, words per minute, swear density, lyrical entropy, LDA topics |
| 5 | [clustering-kmeans-dbscan](clustering-kmeans-dbscan.ipynb) | K-Means and DBSCAN on audio, lyrics and topics |
| 6 | [clustering-hierarchical](clustering-hierarchical.ipynb) | Compares linkage methods and distance metrics |
| 7 | [prediction_modified](prediction_modified.ipynb) | Predicts the artist's area and explains the predictions |
| 8 | [timeseries](timeseries.ipynb) | Clustering, motifs, anomalies and shapelets on audio |

[prediction_original](prediction_original.ipynb) is the same analysis as step 7, but it drops artists with no region instead of filling the region in by hand.

## What we found

### Topics separate songs better than sound does

| K-Means on | k | Silhouette |
|---|---|---|
| Audio features | 3 | 0.19 |
| Lyrics statistics | 3 | 0.23 |
| LDA topic probabilities | 5 | **0.46** |

One of the five topics is clearly **Neapolitan**: its top words include *cchiù*, *pecché*, *aggio* and *nuje*.

Hierarchical clustering comes with a warning: single and average linkage reach the highest silhouette scores, but in our comparison on the full feature set they did it by putting over 99% of the songs in a single cluster.

### Dialect gives the region away

Audio and metadata alone barely beat the baseline (56%). Adding 150 words selected from the lyrics lifts accuracy to 67%, and the most important ones are *roma* and dialect forms such as *nu*, *nun* and *ca*. Artist names were removed from the vocabulary, so the model can't simply read them.

![Learning curves, confusion matrix and top 15 features of the ensemble. Most errors are Centre and South songs predicted as North.](assets/region-ensemble.png)

The model still leans towards the North: it finds 92% of Northern songs, but only 43% of those from the Centre and 32% from the South. Predictions are examined with **SHAP**, **LIME** and an **Explainable Boosting Machine**, an interpretable model that reaches the same 67%.

### Two rappers, two sound signatures

Each song becomes a multivariate series of audio features over time. Shapelets, short patterns learned to tell classes apart, distinguish the two artists in 82% of the 90 test songs.

![Shapelet training curves and confusion matrices. On the test set, 25 of 35 Fedez songs and 49 of 55 Fabri Fibra songs are correct.](assets/shapelets.png)

<sub>ART07024718 = Fedez, ART25707984 = Fabri Fibra</sub>

## Limitations

- **Same artists in train and test.** Songs were split at random, so the models may partly recognise an artist's style rather than a region. Splitting by artist would be a stricter test.
- **Optimistic scores.** The TF-IDF words were selected on the full dataset before the split, and there is no separate validation set for the final models.
- **Region is approximate.** It is one label per artist, and some were filled in by hand.

## Running it

```bash
git clone https://github.com/matteoalessandrucci/datamining-project.git
cd datamining-project
python -m venv .venv && source .venv/bin/activate
pip install jupyter pandas numpy scipy matplotlib seaborn plotly geopandas scikit-learn xgboost nltk fasttext shap lime interpret
jupyter notebook
```

- **Step 3** needs the fastText language model [`lid.176.bin`](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin) (about 130 MB) in the project folder.
- **Step 7** reads `df_target_clustered.csv`, which step 5 generates. The full grid search took about 2.5 hours.
- **Step 8** was run on a Kaggle GPU: it also needs `librosa stumpy tslearn tensorflow tqdm`, and its `/kaggle/...` paths must be adapted. The original MP3s are not included.

## Authors

Matteo Alessandrucci and Matteo Buccolieri, for a Data Mining course project.

# Heart Failure Prediction

A data mining project that predicts heart disease from clinical attributes and looks for natural patient groups. University team project, King Saud University (IT326).

## Data

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) from Kaggle: 918 patients, 12 columns, 508 positive and 410 negative cases.

## Method

1. **Preprocessing:** replaced impossible zero values in blood pressure and cholesterol with the median, capped outliers with the IQR method, encoded categories, and scaled numeric features.
2. **Classification:** Decision Trees using entropy and Gini, each on three train/test splits.
3. **Clustering:** K-Means with K = 2, 3, and 4.

## Results

| Test size | Entropy accuracy | Gini accuracy |
|---|---|---|
| 20% | **81.5%** | 78.8% |
| 30% | 77.2% | 77.5% |
| 40% | 79.6% | 79.3% |

The best model, entropy with a 20% test set, reached 82.7% recall and 85.8% precision. Each figure comes from one random split. `evaluate.py` reproduces them.

For clustering, K = 2 had the highest silhouette score (0.16), which still indicates weak separation.

## Run it

```bash
pip install pandas numpy scikit-learn
python evaluate.py
```

The full analysis is in `final_report.ipynb`. The notebooks were written for Google Colab, so change their `/content/sample_data/` paths to run them locally. Some summary tables in the report differ slightly from its own confusion matrices; the table above follows the matrices.

This is a course project, not a medical tool.

## Team

Rose Alatawi, Rahaf Aldameqh, Qmash Alzabin, Ghadi Altamimi, Lina Alodhaybi. Original repository: [roseal3tb/IT326](https://github.com/roseal3tb/IT326).

# Breast Cancer Predictor

An interactive demo of a classifier for breast tumours. Move the sliders for 30 cell measurements and see how the predicted chance of malignancy changes.

[![CI](https://github.com/Swetanshu575/Cancer-predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Swetanshu575/Cancer-predictor/actions/workflows/ci.yml)

> A learning project. It is not a medical device and must not be used to diagnose anyone.

## Results

Logistic regression with standardised inputs, on 569 tumours (212 malignant):

| Measure | 5-fold cross-validation | Held-out 20% |
| --- | --- | --- |
| Accuracy | 97.4% | 96.5% |
| Malignant cases found (recall) | 94.4% | 92.9% |
| ROC AUC | 0.995 | 0.996 |

About 1 in 18 malignant tumours is missed in cross-validation, which is the number that matters most here. Run `python predictor.py` to reproduce the table.

## Run it

```bash
git clone https://github.com/Swetanshu575/Cancer-predictor.git
cd Cancer-predictor
pip install -r requirements.txt
streamlit run app/main.py
```

Or with Docker:

```bash
docker build -t cancer-predictor .
docker run -p 8501:8501 cancer-predictor
```

## Files

| File | Purpose |
| --- | --- |
| `app/main.py` | Streamlit interface |
| `predictor.py` | Data loading, model and evaluation |
| `data/data.csv` | Breast Cancer Wisconsin (Diagnostic) dataset |

The scaler is fitted inside each training fold, so the test data does not leak into the scores.

## Credits

- Data: [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository.
- The first version followed a tutorial project by [Alejandro AO](https://github.com/alejandro-ao). The model code, evaluation, tests and interface have since been rewritten.

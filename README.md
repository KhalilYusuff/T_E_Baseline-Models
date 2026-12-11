# Practical Machine Learning, three assignments

```
firstAssignment/    customer_churn.csv      firstAssignment.ipynb
secondAssignment/   telco_churn.csv         secondAssignment.ipynb
thirdAssignment/    train.py  api.py  app.py  ethics_report.txt
```

## Setup

Python 3.14.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`tensorflow` and `scikeras` are only needed for the Keras network in the
second assignment. Everything else runs without them.

## First assignment

Open `firstAssignment/firstAssignment.ipynb` and run all. Three baseline
models on the Iranian churn dataset: a decision tree, Gaussian Naive Bayes
and `SGDClassifier`. Takes under a minute.

The data file sits next to the notebook, so the `read_csv` call resolves
without any path setup.

## Second assignment

Open `secondAssignment/secondAssignment.ipynb` and run all. Six models on
the IBM Telco dataset, two searches each, with the preprocessing
alternatives tuned alongside the model parameters.

**This takes about 25 minutes.** Most of it is the Keras network at roughly
two seconds per combination.

## Third assignment

A churn model served over a REST API with a Streamlit frontend. Three
commands, in this order, from inside `thirdAssignment/`:

```
python train.py             # writes model.pickle and artifacts.json
python api.py               # http://127.0.0.1:5000
streamlit run app.py        # http://localhost:8501, in a second terminal
```

`train.py` only needs running once. It reads the data from
`../secondAssignment/telco_churn.csv`.

The API has to be running before the frontend starts, otherwise the page
shows an error telling you so.

### Endpoints

| | |
|---|---|
| `GET /schema` | every input, its type and allowed values |
| `GET /predict?...` | one prediction, features as query arguments |
| `GET /metrics` | metrics and confusion matrix at the current threshold |
| `GET /metrics/curve` | the same metrics across the threshold range |
| `GET /importance` | permutation importance and model coefficients |
| `GET /threshold` | the current threshold and the suggested ones |
| `POST /threshold` | change it, body `{"threshold": 0.42}` |

```
curl 'http://127.0.0.1:5000/predict?gender=Male&SeniorCitizen=0&Partner=No&Dependents=No&tenure=2&PhoneService=Yes&MultipleLines=No&InternetService=Fiber%20optic&OnlineSecurity=No&OnlineBackup=No&DeviceProtection=No&TechSupport=No&StreamingTV=No&StreamingMovies=No&Contract=Month-to-month&PaperlessBilling=Yes&PaymentMethod=Electronic%20check&MonthlyCharges=70.7&TotalCharges=151.65'
```

Features go in as they appear in the data. The fitted pipeline carries the
encoder and the imputer, so the caller never needs the training set's
statistics.

The ethics report is `thirdAssignment/ethics_report.txt`.

## Packaging for submission

`.venv/` is about 2 GB and `.git/` adds more. Neither belongs in the
archive, and the rest comes to roughly 4 MB:

```
tar --exclude='.venv' --exclude='.git' --exclude='__pycache__' \
    --exclude='.DS_Store' --exclude='*.bak*' \
    -czf submission.tar.gz .
```

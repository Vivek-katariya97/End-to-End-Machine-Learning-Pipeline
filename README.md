# End-to-End Machine Learning Pipeline

[![CI](https://github.com/Vivek-katariya97/End-to-End-Machine-Learning-Pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Vivek-katariya97/End-to-End-Machine-Learning-Pipeline/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Predicts which online shopping sessions end in a purchase, using 12,205 real sessions. One command downloads and cleans the data, compares three tuned models, tests the winner and saves everything the Streamlit app needs.

**Result: 0.933 ROC-AUC and 0.685 F1 on held-out data**, where only 15.6% of sessions end in a purchase. Predicting "buys" every time would score 0.271 F1.

## How it works

```mermaid
flowchart LR
    A[Download +<br/>checksum] --> B[Validate, clean,<br/>remove duplicates]
    B --> C[Stratified split<br/>80 / 20]
    C --> D[Feature engineering<br/>+ preprocessing]
    D --> E[Tune 3 models<br/>5-fold CV]
    E --> F[Pick model and<br/>threshold]
    F --> G[Test once]
    G --> H[Reports +<br/>Streamlit app]
```

### Key design decisions
- **The test set is used once.** Tuning, model choice and the decision threshold all use the training data only.
- **Preprocessing is inside the pipeline.** Scaling and encoding are refitted in every fold, so validation rows never influence training, and the app applies the same steps to raw input.
- **Accuracy is not reported as a headline.** Always predicting "no purchase" is about 84% accurate and useless, so models are ranked on the average of F1 and ROC-AUC.

## Results

### Model comparison (5-fold cross-validation)

| Model | ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|---|
| Logistic regression | 0.902 | 0.641 | 0.620 | 0.664 |
| **Random forest (chosen)** | 0.932 | **0.692** | 0.660 | 0.727 |
| XGBoost | 0.932 | 0.688 | 0.631 | 0.756 |

Random forest and XGBoost are effectively tied. A different random split could reverse the order.

![ROC curves for the three models](reports/roc_curves.png)

### Held-out test set (2,441 sessions)

| ROC-AUC | F1 | Precision | Recall |
|---|---|---|---|
| 0.933 | 0.685 | 0.653 | 0.720 |

The model found 275 of 382 purchases, with 146 false alarms.

## What I learned

**One column does most of the work.** `PageValues` comes from Google Analytics and reflects how valuable the pages in a session have been for past purchases. It is a strong signal but may only be known late in a visit, so using this model early in a session would need care.

| Features used (cross-validated) | ROC-AUC | F1 |
|---|---|---|
| All | 0.932 | 0.692 |
| Without the 5 engineered features | 0.932 | 0.691 |
| Without `PageValues` | 0.776 | 0.433 |

**The engineered features did not help.** Tree models could already find those combinations in the raw columns. They are kept here to show the comparison.

![Most important columns](reports/feature_importance.png)

**Errors differ by visitor type.** Predictions are much more precise for new visitors than for returning ones.

| Visitor type | Test sessions | Purchase rate | Precision | Recall |
|---|---|---|---|---|
| New | 344 | 28.2% | 0.890 | 0.753 |
| Returning | 2,084 | 13.7% | 0.598 | 0.709 |

**Purchases are seasonal**, peaking in November.

![Purchase rate by month](reports/purchase_rate_by_month.png)

All numbers are in [`reports/metrics.json`](reports/metrics.json).

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m ml_pipeline.train        # downloads the data and trains, a few minutes
streamlit run app.py
```

Or with Docker, then open http://localhost:8501:

```bash
docker build -t purchase-prediction .
docker run -p 8501:8501 purchase-prediction
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check .
```

The tests use synthetic sessions, so they need no download. They cover cleaning, validation, feature engineering, a full training run and a prediction in the Streamlit app. CI also runs the real pipeline and starts the Docker container.

## Project structure

```
├── ml_pipeline/
│   ├── config.py     # columns, paths, dataset checksum
│   ├── data.py       # download, validate, clean
│   ├── features.py   # feature engineering
│   ├── train.py      # tune, compare, evaluate, explain
│   └── plots.py      # figures
├── app.py            # Streamlit demo
├── reports/          # metrics and figures from the last run
├── tests/
└── Dockerfile
```

## Limitations
- The data covers one shop over one year. The random split does not test how the model handles future months.
- The app shows a model score, not a calibrated probability.

## Roadmap
- [ ] Train on earlier months and test on later ones
- [ ] Calibrate the scores
- [ ] Track experiments with MLflow

## Data
Sakar, C. and Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset). UCI Machine Learning Repository. Licensed under CC BY 4.0.

## License
MIT for the code. The dataset has its own license, above.

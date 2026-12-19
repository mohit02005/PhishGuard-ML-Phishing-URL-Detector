# PhishGuard - ML-Based Phishing URL Detector

PhishGuard is an educational cybersecurity application that uses a Random Forest machine-learning model to classify URLs as potentially phishing or legitimate.

## Features
- Machine-learning URL classification
- 23 URL lexical features
- Phishing probability estimates
- URL risk indicators
- Interactive cyberpunk dashboard
- Model performance analytics
- Feature importance visualization
- SQLite investigation history
- URL search and filtering
- CSV investigation export
- Automated unit tests

## Technologies
- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- SQLite
- HTML and CSS

## Dataset
UCI PhiUSIIL Phishing URL Dataset
https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

Label mapping:
- 0 = Phishing
- 1 = Legitimate

## Installation
Create a virtual environment and install dependencies from requirements.txt.

Download the original dataset and place the CSV in data/raw/.

## Train the Model
Run train_model.py to train the Random Forest classifier and generate evaluation metrics.

## Start the Application
Run app.py and open http://127.0.0.1:5001 in your browser.

## Run Tests
Run: python -m unittest discover -s tests -v

## Machine Learning Evaluation
The model is evaluated using accuracy, precision, recall, F1-score and a confusion matrix.

## Limitations
This is an educational prototype. It analyzes URL text without visiting websites or querying live threat intelligence feeds. Predictions are estimates and do not guarantee website safety.

## Project Status
Version 1.0 - Working educational prototype.

## Domain-Separated Model Evaluation

The project includes two evaluation approaches:

1. Random URL split: baseline evaluation.
2. Domain-separated split: StratifiedGroupKFold evaluation
   grouping records by the dataset Domain field.

### Evaluation Comparison

| Metric | Random Split | Domain Split |
|---|---:|---:|
| Accuracy | 99.43% | 99.50% |
| Phishing Precision | 0.9990 | 0.9983 |
| Phishing Recall | 0.9897 | 0.9917 |
| Phishing F1-score | 0.9943 | 0.9950 |
| Shared Domains | 343 | 0 |

### Domain-Separated Evaluation Details

- Training records: 48,000
- Testing records: 12,000
- Shared training/testing domains: 0
- Algorithm: Random Forest
- Features: 23

The stricter evaluation groups records by domain to prevent
the same dataset domain appearing in both training and testing.

Reproduce this evaluation using:

python evaluate_domain_split.py

The domain-separated model is the current active model.

### Evaluation Limitations

Both evaluations use the same underlying UCI dataset.
Domain separation reduces one form of data leakage but does
not establish performance on independent real-world datasets.

External validation and further testing are necessary
before making production security claims.

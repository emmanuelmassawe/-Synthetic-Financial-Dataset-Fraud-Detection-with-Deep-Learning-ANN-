# -Synthetic-Financial-Dataset-Fraud-Detection-with-Deep-Learning-ANN-

# 💳 Synthetic Financial Dataset — Fraud Detection with Deep Learning (ANN)

A deep learning project that detects fraudulent financial transactions using an Artificial Neural Network (ANN), trained on a large-scale synthetic payments dataset.

---

## 📋 Project Overview

Financial fraud causes billions in losses globally every year. Traditional rule-based systems struggle to keep up with evolving fraud patterns. This project uses a **deep learning approach** — an ANN built with TensorFlow/Keras — to classify transactions as fraudulent or legitimate, leveraging account balance changes, transaction type, and transfer amounts.

**Core question:** Given the details of a financial transaction, can a neural network reliably flag it as fraud?

---

## 🗂️ Files

```
Synthetic_Financial_datasets_log.ipynb     # Main deep learning notebook
Synthetic_Financial_datasets_log.csv       # Input dataset
```

---

## 📊 Dataset

| Property | Detail |
|----------|--------|
| Source | Synthetic Financial Datasets for Fraud Detection (PaySim simulator) |
| Target variable | `isFraud` (binary: 0 = legitimate, 1 = fraud) |
| Class balance | Heavily imbalanced — fraud is a rare event |

**Key columns:**

| Column | Description |
|--------|-------------|
| `step` | Time step of the transaction (hours) |
| `type` | Transaction type (CASH-IN, CASH-OUT, DEBIT, PAYMENT, TRANSFER) |
| `amount` | Transaction amount |
| `oldbalanceOrg` | Sender's balance before transaction |
| `newbalanceOrig` | Sender's balance after transaction |
| `oldbalanceDest` | Receiver's balance before transaction |
| `newbalanceDest` | Receiver's balance after transaction |
| `isFraud` | Target — whether the transaction is fraudulent |
| `isFlaggedFraud` | System flag (dropped — not used as feature) |
| `nameOrig / nameDest` | Account identifiers (dropped — not predictive) |

---

## 🔍 Analysis Pipeline

| Step | Description |
|------|-------------|
| 1 | **Data Loading & Exploration** — Shape, dtypes, fraud/non-fraud counts, transaction types |
| 2 | **Data Cleaning** — Null check and removal, duplicate detection |
| 3 | **Feature Selection** — Dropped `nameOrig`, `nameDest`, `isFlaggedFraud` |
| 4 | **Encoding** — One-hot encoding for `type` (transaction category) |
| 5 | **Train/Test Split** — 80/20 stratified split + Stratified K-Fold (5 splits) |
| 6 | **Resampling** — SMOTE applied to training set to handle extreme class imbalance |
| 7 | **Scaling** — MinMaxScaler on all features |
| 8 | **Model Training** — ANN with Dropout regularisation and EarlyStopping |
| 9 | **Threshold Tuning** — Precision-recall curve to find optimal classification threshold |
| 10 | **Evaluation** — Confusion matrix, classification report, probability distribution analysis |

---

## 🧠 Neural Network Architecture

```
Input Layer  →  Dense(128, ReLU)  →  Dropout(0.5)
             →  Dense(64,  ReLU)  →  Dropout(0.5)
             →  Dense(1,   Sigmoid)
```

| Setting | Value |
|---------|-------|
| Optimiser | Adam |
| Loss function | Binary cross-entropy |
| Batch size | 32 |
| Validation split | 20% of training data |
| Regularisation | Dropout (50%) on both hidden layers |
| Early stopping | Enabled |

### Threshold Tuning
Rather than using the default 0.5 threshold, the model applies **precision-recall curve analysis** to find the optimal threshold that maximises F1 score — critical for imbalanced fraud datasets where a standard threshold produces too many false negatives.

---

## 🤖 Additional Models (Planned / Scaffolded)

The notebook also includes pipeline scaffolding for:

| Model | Search Strategy |
|-------|----------------|
| **Logistic Regression** | RandomizedSearchCV (C, penalty, solver, SMOTE k-neighbours) |
| **XGBoost** | RandomizedSearchCV (n_estimators, learning_rate, max_depth, subsample) |
| **LightGBM** | Imported and available for extension |
| **Random Forest** | Imported and available for extension |

These pipelines integrate preprocessing, SMOTE, and model tuning in a single `sklearn` Pipeline object for clean, leak-free cross-validation.

---

## 🛠️ Tech Stack

```python
tensorflow / keras      # ANN (Sequential, Dense, Dropout, EarlyStopping)
scikeras                # Keras wrapper for scikit-learn compatibility
scikit-learn            # Preprocessing, splitting, metrics, pipelines
xgboost                 # Gradient boosting classifier
lightgbm                # Light gradient boosting
imbalanced-learn        # SMOTE oversampling
pandas / numpy          # Data wrangling
matplotlib / seaborn    # Visualisation
joblib                  # Model serialisation
```

Developed in **Google Colab**.

---

## 🚀 Getting Started

1. Clone or download this repository
2. Install dependencies:
   ```bash
   pip install scikeras tensorflow xgboost lightgbm imbalanced-learn
   ```
3. Open the notebook in Jupyter or Google Colab
4. Place `Synthetic_Financial_datasets_log.csv` in the working directory
5. Run all cells top to bottom

---

## 💼 Business Value

- **Real-time scoring:** The trained ANN can score incoming transactions in milliseconds
- **Reduced false negatives:** Threshold tuning prioritises catching actual fraud over minimising false alarms
- **Scalable pipeline:** The scaffolded ML pipelines allow rapid comparison of classical models against the ANN
- **Cost savings:** Early fraud detection prevents chargebacks, regulatory penalties, and reputational damage

---

## 👤 Author

**Emmanuel J. Lelo**
Deep Learning Project — Financial Fraud Detection
📧 leloemmanuel540@gmail.com

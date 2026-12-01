# Credit Card Default Prediction: Comparative Analysis of Machine Learning Models

**Group:** GroupXX
**Members:** [Name 1 (Roll No.)], [Name 2 (Roll No.), if any]
**Course:** Machine Learning

## 1. Problem Statement
Predict whether a credit card client will default on payment in the next month, using demographic information, credit limit, and six months of repayment history.

- **Problem type:** Binary classification
- **Target variable:** `default payment next month` (0 = no default, 1 = default)
- **Input features:** 23 (LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0, PAY_2 to PAY_6, BILL_AMT1 to BILL_AMT6, PAY_AMT1 to PAY_AMT6)

## 2. Project Questions
1. Can client demographic and payment-history information be used to predict default?
2. Which machine learning model gives the best overall performance?
3. Which features are most important for predicting default?

## 3. Dataset
- **Name:** Default of Credit Card Clients
- **Source:** UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
- **Size:** 30,000 rows, 25 columns (ID + 23 features + target)
- **Class balance:** about 77.9% no default, 22.1% default
- The dataset file is placed in the `Dataset/` folder (`default of credit card clients.xls`).

## 4. Project Structure
```
GroupXX_ML_Project/
├── Code/
│   ├── ML_Project.ipynb
│   └── requirements.txt
├── Report/ML_Project_Report.pdf
├── Presentation/ML_Project_Presentation.pptx
├── Dataset/
│   ├── Dataset_Information.txt
│   └── default of credit card clients.xls
├── README.md
└── Links.txt
```

## 5. How to Run
**Option A: Google Colab (used for this project)**
1. Open `Code/ML_Project.ipynb` in Google Colab.
2. Upload `default of credit card clients.xls` to the Colab file panel (or mount Google Drive and change the path).
3. Run all cells: Runtime > Run all. Tuning cells take several minutes.

**Option B: Local machine**
```
pip install -r Code/requirements.txt
jupyter notebook Code/ML_Project.ipynb
```
Keep the Excel file in the same folder as the notebook, or update the path in the loading cell.

## 6. Environment
- **Python:** [PASTE VERSION, e.g. 3.x.x]
- **Platform:** Google Colab
- **Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost, shap, xlrd (exact versions in `Code/requirements.txt`)
- `random_state=42` is used everywhere for reproducibility.

## 7. Preprocessing Steps
1. Dropped `ID` (identifier only).
2. EDUCATION values 0, 5, 6 merged into 4 (Others); MARRIAGE value 0 merged into 3 (Others).
3. No missing values and no duplicate records were found.
4. Outliers were kept (genuine large bills and payments); tree models are robust to them and scaling is used for distance/linear models.
5. Stratified 70/30 train-test split (21,000 train / 9,000 test).
6. StandardScaler is applied inside a Pipeline (fit on training data only) for Logistic Regression, KNN, and Naive Bayes, to avoid data leakage.
7. Class imbalance handled with `class_weight="balanced"` (LR, DT, RF) and `scale_pos_weight` (XGBoost).

## 8. Models
Baseline: Dummy Classifier (most frequent).
Models: Logistic Regression, Decision Tree, Naive Bayes, KNN, Random Forest, XGBoost.

**Hyperparameter tuning:** `RandomizedSearchCV`, 3-fold stratified CV, scoring = PR-AUC (average precision), on training data only. Tuned models: Random Forest, XGBoost, Logistic Regression.

| Model | Tuned parameters searched | Best CV PR-AUC |
|---|---|---|
| Random Forest | n_estimators, max_depth, min_samples_leaf, max_features | 0.557 |
| XGBoost | n_estimators, max_depth, learning_rate, subsample, colsample_bytree | 0.559 |
| Logistic Regression | C (best = 0.1) | 0.503 |

Best parameters for Random Forest: n_estimators=100, max_depth=6, min_samples_leaf=10, max_features=0.5. For XGBoost, see the notebook output (`xgb_search.best_params_`).

## 9. Evaluation Procedure
All models are evaluated on the same held-out test set (9,000 clients) using Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion matrices. Because the data is imbalanced, Recall, F1, and PR-AUC are given more weight than accuracy.

## 10. Results (test set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (Baseline) | 0.779 | 0.000 | 0.000 | 0.000 | 0.500 | 0.221 |
| Logistic Regression (Tuned) | 0.684 | 0.373 | 0.629 | 0.468 | 0.716 | 0.496 |
| Decision Tree | 0.781 | 0.505 | 0.540 | 0.522 | 0.756 | 0.504 |
| Naive Bayes | 0.736 | 0.429 | 0.583 | 0.494 | 0.727 | 0.485 |
| KNN | 0.809 | 0.631 | 0.328 | 0.432 | 0.740 | 0.478 |
| Random Forest (Tuned) | 0.786 | 0.515 | 0.562 | 0.537 | 0.773 | 0.550 |
| XGBoost (Tuned) | 0.766 | 0.477 | 0.618 | 0.539 | 0.780 | 0.555 |

**Summary**
- All models improve on the baseline in F1, ROC-AUC, and PR-AUC.
- Tuned XGBoost is best on ranking metrics (ROC-AUC 0.780, PR-AUC 0.555); Random Forest is very close on F1. The difference is small and comes from a single split.
- KNN has the highest accuracy but the lowest recall (0.328), so it misses most defaulters.
- Hyperparameter tuning gave only small improvements.
- `PAY_0` (most recent repayment status) is by far the most important feature (XGBoost gain, permutation importance, and SHAP agree). Demographic features have little influence.
- Most missed defaulters (false negatives) had clean recent repayment history.

## 11. Limitations
- Results come from a single train-test split.
- Decision threshold was kept at 0.5 (not tuned).
- Data is from Taiwan (2005) and may not generalise to other settings.
- No income or employment features.
- Feature importance shows association, not causation.

## 12. Future Work
Threshold tuning, comparing SMOTE with class weights, repeated cross-validation, additional features, and external validation.

## 13. Reference for the Dataset
I.-C. Yeh and C.-h. Lien, "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients," *Expert Systems with Applications*, 2009. [Verify volume, pages, and DOI before submission.]

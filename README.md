# Customer Churn Prediction Using Machine Learning

**A comparative study on telecom and banking data**

Data Mining semester project by **Azizullah Asad** (24F-DS-124), Dawood University of Engineering and Technology, Karachi. Submitted to Sir Muhammad Hussain.

## Project overview

The goal is to predict whether a customer will leave a company (churn), compare 8 machine learning models on two industries, and find the factors that influence churn.

## Dataset

| File | Rows | Churn rate |
| --- | ---: | ---: |
| `datasets/raw/Telco-Customer-Churn.csv` (IBM sample data) | 7,043 | 26.5% |
| `datasets/raw/Churn_Modelling.csv` (Bank Churn Modelling) | 10,000 | 20.4% |

Sources: [IBM Telco repository](https://github.com/IBM/telco-customer-churn-on-icp4d) and a [GitHub copy of the Bank Churn Modelling data](https://github.com/sharmaroshan/Churn-Modelling-Dataset).

`datasets/processed/` has the two cleaned files. Encoding is done inside the notebooks, and results are shown in the notebook outputs.

## Repository structure

```text
├── datasets/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 0_raw_notebook.ipynb
│   ├── 1_data_understanding.ipynb
│   ├── 2_data_preprocessing.ipynb
│   ├── 3_feature_engineering.ipynb
│   ├── 4_machine_learning.ipynb
│   ├── 5_model_explainability.ipynb
│   ├── 6_clustering.ipynb
│   ├── 7_semi_supervised.ipynb
│   ├── 8_association_rules.ipynb
│   └── 9_deployment.ipynb
├── models/
├── report/
├── presentation/
├── app.py
├── requirements.txt
└── README.md
```

## What is implemented

1. **Data understanding:** shapes, types, missing values, duplicates, class balance
2. **Preprocessing and EDA:** hidden missing `TotalCharges` values, ID removal, IQR outlier check, churn plots
3. **Feature engineering:** one-hot encoding and mutual information scores
4. **Machine learning:** Logistic Regression, KNN, Decision Tree, Random Forest, SVM, XGBoost, LightGBM, CatBoost
5. **Explainability:** SHAP with a Random Forest
6. **Clustering:** K-Means, Hierarchical, DBSCAN
7. **Semi-supervised learning:** self-training
8. **Association rules:** Apriori
9. **Deployment:** saved models and a Streamlit app

Setup: 80/20 stratified split, 5-fold cross-validation on the training set, and a pipeline of scaling, feature selection (top 80%) and SMOTE.

## Results

Models are ordered by cross-validation F1. All other columns are from the held-out test set.

### Telco

| Model | CV F1 | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 0.6359 | 76.93% | 54.97% | 72.46% | 62.51% | 0.8421 |
| XGBoost | 0.6324 | 76.22% | 53.76% | 74.60% | 62.49% | 0.8404 |
| Random Forest | 0.6296 | 76.51% | 54.19% | 74.33% | 62.68% | 0.8411 |
| Logistic Regression | 0.6262 | 73.74% | 50.33% | 81.28% | 62.17% | 0.8396 |
| LightGBM | 0.6247 | 76.86% | 54.94% | 71.39% | 62.09% | 0.8394 |
| SVM | 0.6217 | 74.95% | 51.95% | 74.87% | 61.34% | 0.8155 |
| Decision Tree | 0.6078 | 74.17% | 50.90% | 75.40% | 60.78% | 0.8236 |
| KNN | 0.6006 | 70.05% | 46.19% | 77.81% | 57.97% | 0.8097 |

### Bank

| Model | CV F1 | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CatBoost | 0.6176 | 82.75% | 55.74% | 73.96% | 63.57% | 0.8752 |
| LightGBM | 0.6157 | 83.55% | 57.96% | 69.78% | 63.32% | 0.8696 |
| Random Forest | 0.6017 | 82.35% | 55.23% | 70.02% | 61.76% | 0.8571 |
| XGBoost | 0.6010 | 80.75% | 51.93% | 72.73% | 60.59% | 0.8648 |
| SVM | 0.5869 | 78.50% | 48.19% | 75.43% | 58.81% | 0.8493 |
| Decision Tree | 0.5657 | 80.10% | 50.80% | 70.52% | 59.05% | 0.8434 |
| KNN | 0.5543 | 75.65% | 44.13% | 73.96% | 55.28% | 0.8308 |
| Logistic Regression | 0.4941 | 71.80% | 39.14% | 69.53% | 50.09% | 0.7785 |

## Other results

- **Clustering (Telco):** K-Means silhouette 0.451; the new, high-charge segment churned at 47%. Bank clusters are weak (about 0.15).
- **Semi-supervised:** self-training gave no consistent gain.
- **Association rules:** new fiber optic customers (Telco) and customers aged 46-55 (Bank) appear often in high-lift churn rules.

## Findings

- **CatBoost** had the highest cross-validation F1 on both datasets. On Telco the top models are very close, so this is not proof that it is always better.
- Logistic Regression was competitive on Telco but the weakest on Bank.
- **Telco:** tenure, fiber optic internet and contract type were the strongest factors by SHAP.
- **Bank:** age, number of products and active-member status were the strongest factors by SHAP.
- Handling class imbalance raised recall and lowered precision.

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Run notebooks 1 to 9 in order. For the web app, run `streamlit run app.py` from the project folder. Notebook 0 is a rough first experiment and is independent.

## Limitations

- Models use fixed settings; no full hyperparameter tuning.
- Results come from one train-test split with cross-validation, without testing on real company data.
- SMOTE is applied to one-hot columns too, which creates in-between values (SMOTENC could be tried).
- SHAP explains the model, not the cause of churn. SHAP uses Random Forest, not CatBoost.

## Future work

Hyperparameter tuning, threshold tuning, larger multi-industry data, customer behaviour over time, and a web app for retention teams.

## Reference

Bogaert, M., & Delaere, L. (2023). Ensemble Methods in Customer Churn Prediction: A Comparative Analysis of the State-of-the-Art. *Mathematics, 11*(5), 1137. [Paper](https://www.mdpi.com/2227-7390/11/5/1137). This project is inspired by the study; it is not an exact replication.

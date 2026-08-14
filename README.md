# 📡 Telecom Churn Prediction System

### Data Science Client Project Portfolio Implementation
**Project Reference:** PR-0017  
**Category:** Telecom – Churn Rate ML

## About

This Streamlit application implements the business objective from the supplied
No-Churn Telecom project brief:

- Understand factors influencing customer migration.
- Create churn risk scores.
- Create `CHURN-FLAG` values for retention campaigns.
- Prioritize high-risk customers for customer-care action.

The original project brief specifies 4,617 records and a SQL table named
`telecom_churn_data`. The original client database was not supplied to this
portfolio project, so the application uses the public IBM Telco Customer Churn
dataset instead. IBM's public repository contains the dataset and demonstrates
the same customer-churn ML workflow.

## Dataset

**IBM Telco Customer Churn dataset**

The public dataset contains 7,043 customers and 21 columns, including customer
attributes, services, contract information, charges, and `Churn`.

Source:
https://github.com/IBM/telco-customer-churn-on-icp4d

The application downloads the CSV at runtime, so you do **not** need to store
the dataset in the GitHub repository.

## ML Models

- Logistic Regression
- Random Forest
- XGBoost

The application compares:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

The model with the highest ROC-AUC is selected for the Streamlit prediction
and customer risk-scoring pages.

## Streamlit Features

### 📊 Dashboard
- Customer count
- Churn rate
- Churn distribution
- Contract/churn analysis
- Dataset preview

### 🔮 Predict Churn
Enter customer information and receive:

- Churn probability
- `CHURN-FLAG`
- Risk tier
- Retention recommendation

### 🎯 Risk Scoring
Scores the complete customer dataset and generates:

- `Churn_Risk_Score`
- `CHURN_FLAG`
- `Risk_Tier`

The results can be downloaded as CSV.

### 🤖 Model Comparison
Compares the three classification algorithms using standard ML metrics.

### 💼 Business Insights
Provides retention actions for high-, medium-, and low-risk customers.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub Deployment

1. Create a GitHub repository.
2. Upload `app.py`, `requirements.txt`, `README.md`, and `.gitignore`.
3. Open Streamlit Community Cloud.
4. Connect the GitHub repository.
5. Select `app.py`.
6. Deploy.

## Important Security Note

The supplied project document contains private SQL database credentials.
Those credentials are **not included** in this portfolio project and should
never be committed to GitHub.

## Portfolio Disclosure

This is a portfolio implementation of the supplied No-Churn Telecom case
study. It does not contain or expose the original client's private database.

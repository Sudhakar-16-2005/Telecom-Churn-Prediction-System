
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import matplotlib.pyplot as plt

st.set_page_config(page_title="No-Churn Telecom", page_icon="📡", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

st.title("📡 Telecom Churn Prediction System")
st.subheader("Customer Churn Prediction & Risk Scoring")
st.caption("Portfolio implementation of DataMites PR-0017 | Telecom – Churn Rate ML")

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_URL)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df

@st.cache_resource
def build_models(df):
    data = df.copy()

    # Feature engineering for the public portfolio dataset.
    data["TotalServices"] = (
        (data["PhoneService"] == "Yes").astype(int)
        + (data["MultipleLines"].isin(["Yes"]).astype(int))
        + (data["OnlineSecurity"] == "Yes").astype(int)
        + (data["OnlineBackup"] == "Yes").astype(int)
        + (data["DeviceProtection"] == "Yes").astype(int)
        + (data["TechSupport"] == "Yes").astype(int)
        + (data["StreamingTV"] == "Yes").astype(int)
        + (data["StreamingMovies"] == "Yes").astype(int)
    )
    data["MonthlyChargePerTenure"] = data["MonthlyCharges"] / data["tenure"].replace(0, 1)

    y = data["Churn"].map({"Yes": 1, "No": 0})
    X = data.drop(columns=["Churn", "customerID"])

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=10,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

    # XGBoost is optional so the app can still run if the package is unavailable.
    try:
        from xgboost import XGBClassifier
        ratio = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=ratio, eval_metric="logloss",
            random_state=42, n_jobs=-1
        )
    except Exception:
        pass

    fitted = {}
    rows = []

    for name, estimator in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", estimator)
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]

        fitted[name] = pipe
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, prob)
        })

    results = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False)
    return data, X, y, fitted, results

try:
    raw = load_data()
    data, X, y, models, results = build_models(raw)
except Exception as e:
    st.error("Unable to load the public dataset.")
    st.exception(e)
    st.stop()

best_name = results.iloc[0]["Model"]
best_model = models[best_name]

st.sidebar.header("📌 Project Navigation")
page = st.sidebar.radio(
    "Select page",
    ["Dashboard", "Predict Churn", "Risk Scoring", "Model Comparison", "Business Insights"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "The app uses the public IBM Telco Customer Churn dataset. "
    "It is used only as a portfolio dataset because the original client SQL data "
    "was not supplied."
)

if page == "Dashboard":
    st.header("📊 Churn Analytics Dashboard")

    churn_rate = y.mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(data):,}")
    c2.metric("Churn Rate", f"{churn_rate:.2f}%")
    c3.metric("Features", f"{X.shape[1]}")
    c4.metric("Best Model", best_name)

    left, right = st.columns(2)

    with left:
        st.subheader("Churn Distribution")
        counts = raw["Churn"].value_counts()
        st.bar_chart(counts)

    with right:
        st.subheader("Contract vs Churn")
        contract_churn = pd.crosstab(raw["Contract"], raw["Churn"])
        st.bar_chart(contract_churn)

    st.subheader("Customer Dataset")
    st.dataframe(raw.head(25), use_container_width=True)

elif page == "Predict Churn":
    st.header("🔮 Individual Customer Churn Prediction")
    st.write("Enter customer information to calculate the churn probability and CHURN-FLAG.")

    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])

    with col2:
        device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"]
        )
        monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
        total = st.number_input("Total Charges", 0.0, 10000.0, monthly * max(tenure, 1))

    if st.button("🚨 Predict Churn", type="primary", use_container_width=True):
        row = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }])

        row["TotalServices"] = (
            (row["PhoneService"] == "Yes").astype(int)
            + (row["MultipleLines"] == "Yes").astype(int)
            + (row["OnlineSecurity"] == "Yes").astype(int)
            + (row["OnlineBackup"] == "Yes").astype(int)
            + (row["DeviceProtection"] == "Yes").astype(int)
            + (row["TechSupport"] == "Yes").astype(int)
            + (row["StreamingTV"] == "Yes").astype(int)
            + (row["StreamingMovies"] == "Yes").astype(int)
        )
        row["MonthlyChargePerTenure"] = row["MonthlyCharges"] / max(tenure, 1)

        probability = float(best_model.predict_proba(row[X.columns])[:, 1][0])
        flag = "YES (1)" if probability >= 0.50 else "NO (0)"

        if probability >= 0.70:
            tier = "HIGH"
        elif probability >= 0.40:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        st.markdown("---")
        a, b, c = st.columns(3)
        a.metric("Churn Risk Score", f"{probability * 100:.2f}%")
        b.metric("CHURN-FLAG", flag)
        c.metric("Risk Tier", tier)

        if tier == "HIGH":
            st.error("🚨 High-risk customer: prioritize retention campaign and customer support.")
        elif tier == "MEDIUM":
            st.warning("⚠️ Medium-risk customer: consider targeted communication or an offer.")
        else:
            st.success("✅ Low-risk customer: no immediate retention intervention required.")

elif page == "Risk Scoring":
    st.header("🎯 Customer Risk Scoring")

    probabilities = best_model.predict_proba(X)[:, 1]
    scored = raw.copy()
    scored["Churn_Risk_Score"] = probabilities
    scored["CHURN_FLAG"] = np.where(probabilities >= 0.50, "YES (1)", "NO (0)")
    scored["Risk_Tier"] = np.select(
        [probabilities >= 0.70, probabilities >= 0.40],
        ["HIGH", "MEDIUM"],
        default="LOW"
    )

    a, b, c = st.columns(3)
    a.metric("High Risk", int((scored["Risk_Tier"] == "HIGH").sum()))
    b.metric("Medium Risk", int((scored["Risk_Tier"] == "MEDIUM").sum()))
    c.metric("Low Risk", int((scored["Risk_Tier"] == "LOW").sum()))

    st.subheader("Highest-Risk Customers")
    show_cols = ["customerID", "tenure", "Contract", "MonthlyCharges",
                 "Churn_Risk_Score", "CHURN_FLAG", "Risk_Tier"]
    st.dataframe(
        scored[show_cols].sort_values("Churn_Risk_Score", ascending=False).head(100),
        use_container_width=True
    )

    csv = scored.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Churn Risk Scores",
        csv,
        "churn_risk_scores.csv",
        "text/csv",
        use_container_width=True
    )

elif page == "Model Comparison":
    st.header("🤖 Model Comparison")

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.3f}",
            "Precision": "{:.3f}",
            "Recall": "{:.3f}",
            "F1": "{:.3f}",
            "ROC-AUC": "{:.3f}"
        }),
        use_container_width=True
    )

    metric = st.selectbox(
        "Performance metric",
        ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    )
    st.bar_chart(results.set_index("Model")[[metric]])

    st.success(
        f"Best model by ROC-AUC: **{best_name}** "
        f"({results.iloc[0]['ROC-AUC']:.3f})"
    )

elif page == "Business Insights":
    st.header("💼 Business Insights & Retention Strategy")

    st.markdown("""
### Project Goal

The original project brief focuses on:

1. Understanding variables influencing customer migration.
2. Creating churn risk scores for retention campaigns.
3. Creating a `CHURN-FLAG` variable for targeted offers.
4. Giving additional attention to high-risk customers through customer care
   and priority support.

### Recommended Retention Actions

| Risk | Business Action |
|---|---|
| 🔴 HIGH | Immediate retention offer + priority customer support |
| 🟠 MEDIUM | Targeted communication + personalized offer |
| 🟢 LOW | Normal customer engagement |

### Key Analysis Areas

- Contract type
- Tenure
- Monthly charges
- Internet service
- Technical support
- Online security and backup
- Payment method
- Customer service / support interactions

This application is designed as a portfolio implementation of the supplied
No-Churn Telecom case study. The original client database was not provided,
so this version uses a public IBM telecom churn dataset with a similar
classification objective.
""")

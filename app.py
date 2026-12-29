
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
import __main__
from custom_transformers import IQRCapping

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Return Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #F4F7FB;
}

section[data-testid="stSidebar"] {
    background-color: #101D35;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #14233F;
    margin-bottom: 5px;
}

.subtitle {
    color: #64748B;
    font-size: 14px;
    margin-bottom: 25px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E6EBF2;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.metric-label {
    color: #64748B;
    font-size: 13px;
    font-weight: 600;
}

.metric-value {
    color: #14233F;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-note {
    color: #94A3B8;
    font-size: 12px;
    margin-top: 5px;
}

.section-card {
    background: white;
    padding: 24px;
    border-radius: 14px;
    border: 1px solid #E6EBF2;
    margin-bottom: 20px;
}

.result-card {
    background: white;
    padding: 30px;
    border-radius: 16px;
    border: 1px solid #E2E8F0;
    text-align: center;
}

.stButton > button {
    background: #0D9488;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 700;
}

.stButton > button:hover {
    background: #0F766E;
    color: white;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E6EBF2;
    padding: 18px;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# 4. ORIGINAL CLEANING FUNCTION - CELL 33
# ============================================================

def clean_features(data):

    data = data.copy()

    text_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    placeholders = [
        "", "?", "-", "tidak diisi",
        "na", "n/a", "nan", "none",
        "null"
    ]

    for col in text_columns:

        data[col] = data[col].map(
            lambda value: value.strip().lower()
            if isinstance(value, str)
            else value
        )

        data[col] = data[col].replace(
            placeholders,
            np.nan
        )

    numeric_columns = [
        "product_weight_kg",
        "promised_delivery_days",
        "order_amount_hike_pct",
        "locker_distance_km",
        "estimated_monthly_spend_usd"
    ]

    for col in numeric_columns:

        if col in data.columns:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

    if "account_age_months" in data.columns:

        account_age = (
            data["account_age_months"]
            .astype("string")
            .str.strip()
            .str.lower()
            .str.replace(
                r"\s*months$",
                "",
                regex=True
            )
        )

        account_age = account_age.replace({
            "<1": "0.5",
            ">20": "21"
        })

        data["account_age_months"] = pd.to_numeric(
            account_age,
            errors="coerce"
        )

    if "product_weight_kg" in data.columns:

        data.loc[
            data["product_weight_kg"] <= 0,
            "product_weight_kg"
        ] = np.nan

    if "promised_delivery_days" in data.columns:

        data.loc[
            data["promised_delivery_days"] < 0,
            "promised_delivery_days"
        ] = np.nan

    if "locker_distance_km" in data.columns:

        data.loc[
            data["locker_distance_km"] < 0,
            "locker_distance_km"
        ] = np.nan

    if "estimated_monthly_spend_usd" in data.columns:

        data.loc[
            data["estimated_monthly_spend_usd"] < 0,
            "estimated_monthly_spend_usd"
        ] = np.nan

    if "order_value_band" in data.columns:

        data["order_value_band"] = (
            data["order_value_band"].replace({
                "oct-49": "10-49"
            })
        )

    if "order_date" in data.columns:

        order_dates = pd.to_datetime(
            data["order_date"],
            format="%m/%d/%Y",
            errors="coerce"
        )

        data["order_month"] = (
            order_dates.dt.month.astype(float)
        )

        data["order_dayofweek"] = (
            order_dates.dt.dayofweek.astype(float)
        )

        data = data.drop(
            columns=["order_date"]
        )

    categorical_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    for col in categorical_columns:

        data[col] = data[col].astype(object)

        data[col] = data[col].where(
            data[col].notna(),
            np.nan
        )

    return data

# ============================================================


# ------------------------------------------------------------
# PICKLE COMPATIBILITY REGISTRATION
# ------------------------------------------------------------

# Register custom objects before loading the model.
# The original pickle references __main__.

__main__.clean_features = clean_features

__main__.IQRCapping = IQRCapping


# 3. MODEL LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR
    / "Model"
    / "best_return_prediction_model.pkl"
)

@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as f:
        bundle = pickle.load(f)

    return bundle

try:

    bundle = load_model()

    model = bundle["model"]

    input_features = bundle["input_features"]

    performance = bundle["performance"]

    feature_importance = pd.DataFrame(
        bundle["feature_importance"]
    )

except Exception as e:

    st.error(f"Model gagal dimuat: {e}")

    st.stop()

# ============================================================
# 5. APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">Return Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">E-Commerce Return Prediction System | '
    'Machine Learning Decision Support Dashboard</div>',
    unsafe_allow_html=True
)

# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "# RETURN INTELLIGENCE"
)

st.sidebar.caption(
    "E-Commerce Analytics Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard Overview",
        "Return Prediction",
        "Batch Prediction",
        "Model Performance",
        "About Model"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Final Model: Voting Classifier"
)

st.sidebar.caption(
    "Version 1.0.0"
)

# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.subheader("Dashboard Overview")

    st.write(
        "Ringkasan performa sistem prediksi retur "
        "berbasis machine learning."
    )

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("Accuracy", performance["accuracy"]),
        ("Precision", performance["precision"]),
        ("Recall", performance["recall"]),
        ("F1-Score", performance["f1_score"])
    ]

    for col, (label, value) in zip(
        [c1, c2, c3, c4],
        metrics
    ):

        with col:

            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value*100:.2f}%</div>
                    <div class="metric-note">Final test performance</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("")

    left, right = st.columns(2)

    with left:

        st.markdown("### Model Performance")

        metric_df = pd.DataFrame({
            "Metric": [
                "Accuracy",
                "Precision",
                "Recall",
                "F1-Score"
            ],
            "Score": [
                performance["accuracy"],
                performance["precision"],
                performance["recall"],
                performance["f1_score"]
            ]
        })

        fig = px.bar(
            metric_df,
            x="Metric",
            y="Score",
            text=metric_df["Score"].map(
                lambda x: f"{x:.2%}"
            ),
            color="Score",
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            yaxis_range=[0, 1],
            showlegend=False,
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.markdown("### Feature Importance")

        top_features = feature_importance.sort_values(
            "Importance Mean",
            ascending=True
        ).tail(10)

        fig = px.bar(
            top_features,
            x="Importance Mean",
            y="Feature",
            orientation="h",
            color="Importance Mean",
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "Model final menggunakan Voting Classifier "
        "dengan Hyperparameter Tuning."
    )

# ============================================================
# 8. INPUT FORM
# ============================================================

def prediction_form():

    st.subheader("Customer Order Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            customer_city = st.text_input(
                "Customer City",
                "Jakarta"
            )

            product_weight_kg = st.number_input(
                "Product Weight (kg)",
                min_value=0.0,
                value=1.0
            )

            customer_segment = st.selectbox(
                "Customer Segment",
                [
                    "consumer",
                    "enterprise",
                    "premium",
                    "small business"
                ]
            )

            order_priority = st.selectbox(
                "Order Priority",
                [
                    "low",
                    "normal",
                    "high",
                    "urgent"
                ]
            )

            package_size = st.selectbox(
                "Package Size",
                [
                    "small",
                    "medium",
                    "large",
                    "oversized"
                ]
            )

            product_category = st.selectbox(
                "Product Category",
                [
                    "automotive",
                    "beauty",
                    "books",
                    "electronics",
                    "fashion",
                    "grocery",
                    "health & personal care",
                    "home & kitchen",
                    "office supplies",
                    "pet supplies",
                    "sports & fitness",
                    "toys"
                ]
            )

            account_age_months = st.number_input(
                "Account Age (Months)",
                min_value=0.0,
                value=12.0
            )

            order_value_band = st.selectbox(
                "Order Value Band",
                [
                    "10-49",
                    "50-99",
                    "100-499",
                    "500-999",
                    "1000+"
                ]
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "bank transfer",
                    "cash on delivery",
                    "credit card",
                    "debit card",
                    "digital wallet",
                    "paypal"
                ]
            )

        with col2:

            promised_delivery_days = st.number_input(
                "Promised Delivery Days",
                min_value=0.0,
                value=5.0
            )

            order_date = st.date_input(
                "Order Date"
            )

            shipping_method = st.selectbox(
                "Shipping Method",
                [
                    "economy",
                    "express",
                    "international",
                    "same day",
                    "standard"
                ]
            )

            order_amount_hike_pct = st.number_input(
                "Order Amount Hike (%)",
                value=15.0
            )

            locker_distance_km = st.number_input(
                "Locker Distance (km)",
                min_value=0.0,
                value=3.0
            )

            preferred_contact_channel = st.selectbox(
                "Preferred Contact Channel",
                [
                    "app push",
                    "email",
                    "phone",
                    "sms"
                ]
            )

            estimated_monthly_spend_usd = st.number_input(
                "Estimated Monthly Spend (USD)",
                min_value=0.0,
                value=300.0
            )

            origin_zone_code = st.text_input(
                "Origin Zone Code",
                "csv-bc-106"
            )

        submitted = st.form_submit_button(
            "Predict Return",
            use_container_width=True
        )

    if submitted:

        raw_data = pd.DataFrame([{
            "customer_city": customer_city,
            "product_weight_kg": product_weight_kg,
            "customer_segment": customer_segment,
            "order_priority": order_priority,
            "package_size": package_size,
            "product_category": product_category,
            "account_age_months": account_age_months,
            "order_value_band": order_value_band,
            "payment_method": payment_method,
            "promised_delivery_days": promised_delivery_days,
            "order_date": order_date.strftime("%m/%d/%Y"),
            "shipping_method": shipping_method,
            "order_amount_hike_pct": order_amount_hike_pct,
            "locker_distance_km": locker_distance_km,
            "preferred_contact_channel": preferred_contact_channel,
            "estimated_monthly_spend_usd": estimated_monthly_spend_usd,
            "origin_zone_code": origin_zone_code
        }])

        try:

            # Pipeline performs cleaning internally.
            model_input = raw_data.reindex(
                columns=input_features
            )

            prediction = int(
                model.predict(model_input)[0]
            )

            probability = model.predict_proba(
                model_input
            )[0]

            return_probability = float(probability[1])

            st.markdown("---")

            st.subheader("Prediction Result")

            r1, r2 = st.columns(2)

            with r1:

                if prediction == 1:

                    st.error("PREDICTED: RETURN")

                    st.metric(
                        "Return Probability",
                        f"{return_probability:.2%}"
                    )

                else:

                    st.success("PREDICTED: NO RETURN")

                    st.metric(
                        "Return Probability",
                        f"{return_probability:.2%}"
                    )

            with r2:

                st.markdown("### Probability Distribution")

                probability_df = pd.DataFrame({
                    "Class": [
                        "Tidak Retur",
                        "Retur"
                    ],
                    "Probability": probability
                })

                fig = px.pie(
                    probability_df,
                    names="Class",
                    values="Probability",
                    hole=0.55
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            st.caption(
                "Prediksi merupakan estimasi model, "
                "bukan kepastian bahwa pesanan akan diretur."
            )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

# ============================================================
# 9. RETURN PREDICTION PAGE
# ============================================================

if page == "Return Prediction":

    st.subheader("Individual Return Prediction")

    st.write(
        "Masukkan informasi pesanan untuk memperkirakan "
        "kemungkinan retur."
    )

    prediction_form()

# ============================================================
# 10. BATCH PREDICTION PAGE
# ============================================================

if page == "Batch Prediction":

    st.subheader("Batch Return Prediction")

    st.write(
        "Unggah file CSV berisi data pesanan "
        "untuk prediksi secara massal."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(uploaded_file)

            st.write("Uploaded Data")

            st.dataframe(
                batch_data.head(),
                use_container_width=True
            )

            if st.button("Run Batch Prediction"):

                missing_columns = [
                    col for col in input_features
                    if col not in batch_data.columns
                ]

                if missing_columns:

                    st.error(
                        f"Missing required columns: {missing_columns}"
                    )

                    st.stop()

                # Pipeline performs cleaning internally.
                model_input = batch_data.reindex(
                    columns=input_features
                )

                predictions = model.predict(
                    model_input
                )

                probabilities = model.predict_proba(
                    model_input
                )[:, 1]

                results = batch_data.copy()

                results["Prediction"] = predictions

                results["Prediction Label"] = [
                    "Retur" if value == 1 else "Tidak Retur"
                    for value in predictions
                ]

                results["Return Probability"] = probabilities

                st.success(
                    f"Prediksi berhasil: {len(results)} pesanan."
                )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    csv,
                    "return_prediction_results.csv",
                    "text/csv"
                )

        except Exception as e:

            st.error(
                f"Batch prediction error: {e}"
            )

# ============================================================
# 11. MODEL PERFORMANCE PAGE
# ============================================================

if page == "Model Performance":

    st.subheader("Final Model Performance")

    metrics_df = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Value": [
            performance["accuracy"],
            performance["precision"],
            performance["recall"],
            performance["f1_score"]
        ]
    })

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Feature Importance")

    importance_sorted = feature_importance.sort_values(
        "Importance Mean",
        ascending=False
    )

    fig = px.bar(
        importance_sorted,
        x="Importance Mean",
        y="Feature",
        orientation="h",
        color="Importance Mean",
        color_continuous_scale="Teal"
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"},
        plot_bgcolor="white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ============================================================
# 12. ABOUT MODEL PAGE
# ============================================================

if page == "About Model":

    st.subheader("About the Machine Learning Model")

    st.markdown("""
    ### E-Commerce Return Prediction System

    Sistem ini dikembangkan untuk memperkirakan kemungkinan
    pesanan e-commerce mengalami retur.

    **Final Algorithm:** Voting Classifier

    **Scenario:** Hyperparameter Tuning

    **Base Learners:**
    - Logistic Regression
    - K-Nearest Neighbors
    - Decision Tree

    **Preprocessing:**
    - Data Cleaning
    - Missing Value Imputation
    - IQR Outlier Capping
    - Standard Scaling
    - One-Hot Encoding
    - Random Oversampling

    **Evaluation Metric:**
    - Accuracy
    - Precision
    - Recall
    - F1-Score
    """)

    st.info(
        "Model menggunakan 17 fitur input dan telah "
        "dievaluasi pada 5.000 data testing."
    )

# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.caption(
    "Return Intelligence | E-Commerce Return Prediction System | "
    "Machine Learning Capstone Project"
)

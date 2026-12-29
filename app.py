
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
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{--navy:#10243A;--navy2:#193B55;--teal:#0F9D91;--ink:#172B3A;--muted:#718096;--line:#E4EBF1;--canvas:#F4F7FA;}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:var(--canvas);color:var(--ink)}
[data-testid="stHeader"]{background:rgba(244,247,250,.92)}
.block-container{max-width:1480px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3,h4{font-family:'Manrope',sans-serif!important;color:var(--navy)!important;letter-spacing:-.035em}
h1{font-size:2.15rem!important;font-weight:800!important}h2{font-size:1.55rem!important;font-weight:750!important}h3{font-size:1.12rem!important;font-weight:750!important}
p,label,li{color:#425466}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#10243A 0%,#17344D 100%);border-right:1px solid rgba(255,255,255,.06)}
section[data-testid="stSidebar"]>div{padding-top:1.5rem}
section[data-testid="stSidebar"] *{color:#EAF2F7}
section[data-testid="stSidebar"] div[role="radiogroup"]{gap:5px}
section[data-testid="stSidebar"] div[role="radiogroup"] label{background:transparent;border:1px solid transparent;border-radius:10px;padding:9px 11px;transition:all .18s ease}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:rgba(255,255,255,.08);border-color:rgba(255,255,255,.08)}
section[data-testid="stSidebar"] div[role="radiogroup"] label p{color:#DCE8F0!important;font-weight:600;font-size:13px}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"]{background:rgba(15,157,145,.22);border:1px solid rgba(58,211,194,.3)}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] p{color:#fff!important}
.main-title{font-family:'Manrope',sans-serif;font-size:34px;font-weight:800;color:var(--navy);letter-spacing:-.04em;margin-bottom:4px}
.subtitle{color:var(--muted);font-size:14px;margin-bottom:22px}
.metric-card{background:#fff;padding:20px;border-radius:15px;border:1px solid var(--line);box-shadow:0 5px 18px rgba(22,45,66,.04);min-height:126px}
.metric-label{color:#718096;font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
.metric-value{color:var(--navy);font-family:'Manrope',sans-serif;font-size:29px;font-weight:800;margin-top:9px}
.metric-note{color:#94A3B2;font-size:11px;margin-top:4px}
.section-card,.result-card{background:#fff;padding:23px;border-radius:15px;border:1px solid var(--line);box-shadow:0 5px 18px rgba(22,45,66,.025);margin-bottom:18px}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"]>button{background:var(--teal);color:#fff;border:0;border-radius:9px;padding:10px 20px;font-weight:700;transition:all .18s ease}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"]>button:hover{background:#087D76;color:#fff;border:0;transform:translateY(-1px)}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]>div,.stDateInput input{border-radius:9px!important}
div[data-testid="stMetric"]{background:#fff;border:1px solid var(--line);padding:17px;border-radius:12px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:10px;overflow:hidden}
div[data-testid="stAlert"]{border-radius:11px}
.hero-panel{background:linear-gradient(115deg,#10243A 0%,#1B4860 72%,#117F80 130%);padding:27px 30px;border-radius:18px;color:#fff;margin:5px 0 23px;box-shadow:0 12px 28px rgba(16,36,58,.12)}
.hero-kicker{color:#9CE5DC;font-size:10px;font-weight:800;letter-spacing:.15em;text-transform:uppercase}
.hero-title{color:#fff;font-family:'Manrope',sans-serif;font-size:25px;font-weight:800;margin:7px 0}
.hero-copy{color:#D5E4EC;font-size:13px;max-width:760px;line-height:1.6}
.panel-heading{color:var(--navy);font-family:'Manrope',sans-serif;font-size:15px;font-weight:800;margin:8px 0 4px}
.panel-description{color:var(--muted);font-size:12px;margin-bottom:12px}
.info-strip{padding:13px 15px;border-radius:11px;background:#EAF5F7;border:1px solid #D8EAED;color:#355B69;font-size:12px}
.footer{text-align:center;color:#91A0AE;font-size:10px;padding:20px 0 0;letter-spacing:.03em}
hr{border-color:var(--line)}
@media(max-width:800px){.block-container{padding:1rem}.hero-title{font-size:21px}.metric-value{font-size:24px}}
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
    """<div class="sidebar-brand"><div class="brand-mark">R</div><div class="brand-name">RETURN INTELLIGENCE</div><div class="brand-caption">Predictive Analytics Platform</div></div><div class="nav-caption">Workspace</div>""",
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "MAIN MENU",
    [
        "Dashboard",
        "Return Prediction",
        "Batch Prediction",
        "Model Insights",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    """<div class="nav-caption" style="margin-top:22px">System</div><div class="sidebar-status"><div class="sidebar-status-title"><span class="status-dot"></span>MODEL STATUS · ACTIVE</div><div class="sidebar-status-model">Voting Classifier</div><div class="sidebar-version">Version 1.0.0 · Hyperparameter Tuning</div></div>""",
    unsafe_allow_html=True
)

# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard":

    st.markdown('<div class="hero-panel"><div class="hero-kicker">MACHINE LEARNING DECISION SUPPORT</div><div class="hero-title">Understand return risk. Make better decisions.</div><div class="hero-copy">A central view of model performance, important predictive features, and the tools available to estimate e-commerce return risk.</div></div>', unsafe_allow_html=True)
    st.subheader("Performance at a glance")
    st.caption("Evaluation metrics below summarize the final model performance on the held-out test dataset.")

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

        st.markdown("### Model performance profile")
        st.caption("Comparison of the four evaluation metrics.")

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

        st.markdown("### Top predictive features")
        st.caption("Features with the highest reported importance scores.")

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

    st.markdown('<div class="panel-heading">Get started</div>', unsafe_allow_html=True)
    guide_cols = st.columns(3)
    guide_items = [
        ("01", "Predict an order", "Enter customer, product, and delivery information to estimate return probability."),
        ("02", "Process a data file", "Upload a CSV to generate predictions for multiple orders and export the results."),
        ("03", "Explore model quality", "Review evaluation metrics and feature importance to understand model behavior.")
    ]
    for guide_col, (number, title, description) in zip(guide_cols, guide_items):
        with guide_col:
            st.markdown(f'<div class="section-card" style="min-height:142px"><div style="color:#0F9D91;font-size:11px;font-weight:800;letter-spacing:.12em">{number}</div><div class="panel-heading" style="margin-top:8px">{title}</div><div class="panel-description" style="margin-top:7px;margin-bottom:0">{description}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="info-strip">Interpretation note: model metrics describe performance on the evaluation dataset. Individual predictions are estimates and should be considered alongside operational context.</div>', unsafe_allow_html=True)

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
            "Generate return prediction",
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

            st.subheader("Prediction result")

            r1, r2 = st.columns(2)

            with r1:

                if prediction == 1:

                    st.error("RETURN PREDICTED")

                    st.metric(
                        "Return probability",
                        f"{return_probability:.2%}"
                    )

                else:

                    st.success("NO RETURN PREDICTED")

                    st.metric(
                        "Return probability",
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

    st.subheader("Estimate return probability")

    st.write(
        "Enter customer, product, and delivery details to estimate the likelihood that an order will be returned."
    )

    prediction_form()

# ============================================================
# 10. BATCH PREDICTION PAGE
# ============================================================

if page == "Batch Prediction":

    st.subheader("Score multiple orders")

    st.write(
        "Upload a CSV file containing order records to generate predictions in one run."
    )

    uploaded_file = st.file_uploader(
        "Upload order data (CSV)",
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

            if st.button("Run batch prediction"):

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
                    "Return" if value == 1 else "No Return"
                    for value in predictions
                ]

                results["Return Probability"] = probabilities

                st.success(
                    f"Prediction completed successfully for {len(results):,} orders."
                )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Download prediction results",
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

if page == "Model Insights":

    st.subheader("Final model performance")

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

if page == "Model Information":

    st.subheader("Model information")

    st.markdown("""
    ### E-Commerce Return Prediction System

    This application estimates the likelihood that an e-commerce order will be returned using customer, product, order, and delivery attributes. It is designed as an analytical decision-support tool, not as a guarantee of customer behavior.

    **Final algorithm:** Voting Classifier

    **Training scenario:** Hyperparameter Tuning

    **Base learners:**
    - Logistic Regression
    - K-Nearest Neighbors
    - Decision Tree

    **Preprocessing workflow:**
    - Data Cleaning
    - Missing Value Imputation
    - IQR Outlier Capping
    - Standard Scaling
    - One-Hot Encoding
    - Random Oversampling

    **Evaluation metrics:**
    - Accuracy
    - Precision
    - Recall
    - F1-Score
    """)

    st.info(f"The deployed model expects {len(input_features)} input features. Predictions should be interpreted as estimates and should not be used as the sole basis for customer-level decisions.")

# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown('<div class="footer">RETURN INTELLIGENCE · E-COMMERCE RETURN PREDICTION SYSTEM<br>Machine Learning Capstone Project · Version 1.0.0</div>', unsafe_allow_html=True)

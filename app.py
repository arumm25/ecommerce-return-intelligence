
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
.block-container{max-width:1480px;padding-top:3.25rem;padding-bottom:3.5rem}
h1,h2,h3,h4{font-family:'Manrope',sans-serif!important;color:var(--navy)!important;letter-spacing:-.035em}
h1{font-size:2.15rem!important;font-weight:800!important}h2{font-size:1.55rem!important;font-weight:750!important}h3{font-size:1.12rem!important;font-weight:750!important}
p,label,li{color:#425466}

section[data-testid="stSidebar"]{background:linear-gradient(180deg,#10243A 0%,#17344D 100%);border-right:1px solid rgba(255,255,255,.06)}
section[data-testid="stSidebar"]>div{padding-top:1.35rem}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"]{color:#EAF2F7}
.brand-lockup{display:flex;align-items:center;gap:11px;padding:7px 2px 24px;border-bottom:1px solid rgba(255,255,255,.15)}
.brand-symbol{width:42px;height:42px;flex:0 0 42px;border-radius:13px;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#20B6A8,#087D83);color:#fff;font-family:'Manrope',sans-serif;font-size:14px;font-weight:800;letter-spacing:-.04em;box-shadow:0 7px 18px rgba(0,0,0,.18)}
.brand-copy{min-width:0}
.brand-name{color:#F7FBFD;font-family:'Manrope',sans-serif;font-size:14px;font-weight:800;letter-spacing:.045em;white-space:nowrap}
.brand-caption{color:#9DB3C4;font-size:12px;margin-top:5px;white-space:nowrap}
.sidebar-section-label{color:#8FA8BA;font-size:12px;font-weight:800;letter-spacing:.14em;margin:23px 0 9px}
/* Independent sidebar scrolling for shorter screens. */
section[data-testid="stSidebar"]>div,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]{
    height:100vh!important; max-height:100vh!important;
    overflow-y:auto!important; overflow-x:hidden!important;
    scrollbar-width:thin; scrollbar-color:rgba(190,211,224,.42) transparent;
}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar{width:6px}
section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb{background:rgba(190,211,224,.38);border-radius:8px}

/* Clean text-only navigation buttons. */
section[data-testid="stSidebar"] [data-testid="stButton"]{margin:0 0 8px 0}
section[data-testid="stSidebar"] [data-testid="stButton"] button{
    min-height:50px;
    justify-content:flex-start;
    text-align:left;
    padding:11px 15px;
    border-radius:11px;
    font-size:15px!important;
    font-weight:800!important;
    letter-spacing:.01em;
    opacity:1!important;
    text-shadow:none!important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button p,
section[data-testid="stSidebar"] [data-testid="stButton"] button span{
    color:#FFFFFF!important;
    font-size:15px!important;
    font-weight:800!important;
    opacity:1!important;
    text-shadow:none!important;
}
/* Inactive items: white, bold text on a dark-blue button. */
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]{
    color:#FFFFFF!important;
    background:#203B55!important;
    border:1px solid #36536D!important;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="secondary"]:hover{
    color:#FFFFFF!important;
    background:#2A4B67!important;
    border-color:#6D8AA3!important;
}
/* Active item: brighter teal background with strong white text. */
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]{
    color:#FFFFFF!important;
    background:#087F78!important;
    border:1px solid #38CFC0!important;
    box-shadow:inset 4px 0 0 #75F0DF;
}
section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover{
    color:#FFFFFF!important;
    background:#07958B!important;
}
.nav-context{margin-top:20px;padding:13px 13px 14px;border-radius:12px;background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.09)}
.nav-context-label{font-size:11px;letter-spacing:.13em;font-weight:800;color:#83B9BC}
.nav-context-title{font-family:'Manrope',sans-serif;font-size:15px;font-weight:800;color:#fff;margin:6px 0 4px}
.nav-context-copy{font-size:12px;line-height:1.6;color:#AFC2D0}
.sidebar-system{margin-top:24px;padding:15px 2px 0;border-top:1px solid rgba(255,255,255,.15)}
.system-heading{font-size:11px;letter-spacing:.12em;font-weight:800;color:#9DB3C4;display:flex;justify-content:space-between;align-items:center}
.system-live{font-size:10px;color:#6FE0C8;letter-spacing:.04em}
.system-model{font-size:14px;color:#F1F6F9;font-weight:700;margin-top:11px}
.system-meta,.system-version{font-size:12px;color:#9DB3C4;margin-top:4px}
.page-heading{padding:10px 0 22px;margin:0 0 14px;border-bottom:1px solid #E3EAF0}
.page-eyebrow{font-size:12px;font-weight:800;letter-spacing:.15em;color:#0F928A;margin-bottom:9px}
.page-title{font-family:'Manrope',sans-serif;font-size:36px;font-weight:800;line-height:1.2;color:#10243A;letter-spacing:-.045em}
.page-description{font-size:15px;color:#718096;margin-top:10px;max-width:900px;line-height:1.65}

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
@media(max-width:800px){.block-container{padding:1rem}.hero-title{font-size:21px}.metric-value{font-size:24px}.page-title{font-size:29px}.brand-name{font-size:12px}}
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
# 5. NAVIGATION & PAGE IDENTITY
# ============================================================

NAV_ITEMS = {
    "Overview": "Dashboard",
    "Single prediction": "Return Prediction",
    "Batch prediction": "Batch Prediction",
    "Model performance": "Model Insights",
    "Model details": "Model Information",
}

NAV_DESCRIPTIONS = {
    "Dashboard": "A concise view of model quality and the strongest return-risk signals.",
    "Return Prediction": "Assess one order using customer, product, payment, and delivery details.",
    "Batch Prediction": "Score multiple orders from a CSV file and export the prediction results.",
    "Model Insights": "Review evaluation metrics and the features contributing most to predictions.",
    "Model Information": "Explore the model architecture, preprocessing workflow, and limitations.",
}

PAGE_HEADERS = {
    "Dashboard": (
        "RETURN ANALYTICS",
        "Return risk overview",
        "Monitor model quality and explore the strongest signals associated with order returns."
    ),
    "Return Prediction": (
        "PREDICTION WORKSPACE",
        "Single-order assessment",
        "Enter an order profile to estimate its return probability using the deployed model."
    ),
    "Batch Prediction": (
        "PREDICTION WORKSPACE",
        "Batch order assessment",
        "Upload order records, validate the required fields, and generate predictions at scale."
    ),
    "Model Insights": (
        "MODEL EVALUATION",
        "Performance and predictive drivers",
        "Review the final test metrics and the relative importance of the model input features."
    ),
    "Model Information": (
        "TECHNICAL REFERENCE",
        "Model documentation",
        "Understand the selected algorithm, its component learners, and the end-to-end workflow."
    ),
}

st.sidebar.markdown(
    '''
    <div class="brand-lockup">
        <div class="brand-symbol">RI</div>
        <div class="brand-copy">
            <div class="brand-name">RETURN INTELLIGENCE</div>
            <div class="brand-caption">E-commerce risk analytics</div>
        </div>
    </div>
    <div class="sidebar-section-label">WORKSPACE</div>
    ''',
    unsafe_allow_html=True
)

# Text-only navigation buttons: no decorative icons or radio controls.
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"

for nav_label, target_page in NAV_ITEMS.items():
    if st.sidebar.button(
        nav_label,
        key=f"nav_{target_page.lower().replace(' ', '_')}",
        use_container_width=True,
        type="primary" if st.session_state.active_page == target_page else "secondary"
    ):
        st.session_state.active_page = target_page
        st.rerun()

page = st.session_state.active_page

st.sidebar.markdown(
    f'''
    <div class="nav-context">
        <div class="nav-context-label">CURRENT VIEW</div>
        <div class="nav-context-title">{page}</div>
        <div class="nav-context-copy">{NAV_DESCRIPTIONS[page]}</div>
    </div>
    <div class="sidebar-system">
        <div class="system-heading">MODEL STATUS <span class="system-live">● LIVE</span></div>
        <div class="system-model">Voting Classifier</div>
        <div class="system-meta">3 base learners · Soft voting</div>
        <div class="system-version">Release 1.0.0</div>
    </div>
    ''',
    unsafe_allow_html=True
)

def render_page_header(page_name):
    eyebrow, title, description = PAGE_HEADERS[page_name]
    st.markdown(
        f'''
        <div class="page-heading">
            <div class="page-eyebrow">{eyebrow}</div>
            <div class="page-title">{title}</div>
            <div class="page-description">{description}</div>
        </div>
        ''',
        unsafe_allow_html=True
    )

render_page_header(page)


# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard":

    st.markdown('<div class="hero-panel"><div class="hero-kicker">DECISION SUPPORT SNAPSHOT</div><div class="hero-title">Understand the signals behind order returns.</div><div class="hero-copy">Track the model’s evaluation results, identify the strongest predictive drivers, and move directly into single-order or batch assessment.</div></div>', unsafe_allow_html=True)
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

    st.subheader("Order profile")
    st.caption("Provide the order attributes below. The model will process the inputs using the same preprocessing pipeline used during training.")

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
            st.markdown("## Prediction assessment")
            st.caption(
                "The result below combines the model's predicted class with the probability "
                "estimated for each outcome."
            )

            no_return_probability = float(probability[0])
            return_probability = float(probability[1])

            # Probability bands are descriptive guidance for users, not model confidence
            # scores and not separately calibrated business-risk categories.
            if return_probability < 0.30:
                risk_band = "LOWER RETURN LIKELIHOOD"
                risk_color = "#13856D"
                interpretation = (
                    "The model estimates a relatively low likelihood of return. "
                    "The predicted class is consistent with the probability being below 50%."
                )
                recommended_action = (
                    "Continue the standard order-fulfilment process. Apply normal delivery "
                    "monitoring and retain the usual customer-service procedures."
                )
            elif return_probability < 0.60:
                risk_band = "MODERATE RETURN LIKELIHOOD"
                risk_color = "#B7791F"
                interpretation = (
                    "The estimated return probability is not negligible, but it remains below "
                    "or close to the model's 50% classification threshold. Review the order "
                    "details before taking any exceptional action."
                )
                recommended_action = (
                    "Consider routine follow-up on delivery progress and check that order, "
                    "payment, and delivery details are accurate. Avoid automatically delaying "
                    "or cancelling the order."
                )
            elif return_probability < 0.80:
                risk_band = "ELEVATED RETURN LIKELIHOOD"
                risk_color = "#C05621"
                interpretation = (
                    "The model estimates a higher likelihood of return. This is a useful "
                    "screening signal for prioritising an operational review, not a certainty."
                )
                recommended_action = (
                    "Prioritise a manual review of the order details. Where appropriate, "
                    "confirm delivery information and provide proactive customer support."
                )
            else:
                risk_band = "HIGH RETURN LIKELIHOOD"
                risk_color = "#B8323A"
                interpretation = (
                    "The model estimates a high likelihood of return. Treat this as a priority "
                    "for review while retaining normal customer and fulfilment safeguards."
                )
                recommended_action = (
                    "Prioritise a manual check of address, product, payment, and delivery "
                    "information. Consider proactive customer contact where operationally appropriate."
                )

            if prediction == 1:
                decision_label = "RETURN PREDICTED"
                decision_color = "#B8323A"
                decision_background = "#FFF1F0"
                decision_explanation = (
                    "The model's predicted class is Return because the estimated return "
                    "probability is at least the default 50% decision threshold."
                )
            else:
                decision_label = "NO RETURN PREDICTED"
                decision_color = "#13795B"
                decision_background = "#EAF7F1"
                decision_explanation = (
                    "The model's predicted class is No Return because the estimated return "
                    "probability is below the default 50% decision threshold."
                )

            result_left, result_right = st.columns([1.05, 0.95], gap="large")

            with result_left:
                st.markdown(
                    f"""
                    <div style="
                        background:{decision_background};
                        border:1px solid {decision_color}33;
                        border-left:6px solid {decision_color};
                        border-radius:14px;
                        padding:20px 22px;
                        margin:4px 0 14px 0;">
                        <div style="font-size:12px;font-weight:800;letter-spacing:.12em;
                                    color:{decision_color};margin-bottom:8px;">
                            MODEL DECISION
                        </div>
                        <div style="font-size:25px;font-weight:800;color:#17324A;
                                    line-height:1.2;">
                            {decision_label}
                        </div>
                        <div style="font-size:14px;line-height:1.6;color:#425466;
                                    margin-top:9px;">
                            {decision_explanation}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                metric_return, metric_no_return = st.columns(2)
                with metric_return:
                    st.metric(
                        "Return probability",
                        f"{return_probability:.2%}"
                    )
                with metric_no_return:
                    st.metric(
                        "No-return probability",
                        f"{no_return_probability:.2%}"
                    )

                st.markdown(
                    f"""
                    <div style="background:#FFFFFF;border:1px solid #E2EAF0;
                                border-radius:12px;padding:15px 17px;margin-top:8px;">
                        <div style="font-size:11px;font-weight:800;letter-spacing:.1em;
                                    color:#718096;">PROBABILITY INTERPRETATION</div>
                        <div style="font-size:16px;font-weight:800;color:{risk_color};
                                    margin-top:6px;">{risk_band}</div>
                        <div style="font-size:14px;line-height:1.65;color:#425466;
                                    margin-top:7px;">{interpretation}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with result_right:
                st.markdown("### Probability distribution")
                probability_df = pd.DataFrame({
                    "Outcome": ["No Return", "Return"],
                    "Probability": [no_return_probability, return_probability]
                })

                fig = px.pie(
                    probability_df,
                    names="Outcome",
                    values="Probability",
                    hole=0.62,
                    color="Outcome",
                    color_discrete_map={
                        "No Return": "#1D5F83",
                        "Return": "#21A99A"
                    }
                )
                fig.update_traces(
                    textposition="inside",
                    texttemplate="%{percent:.1%}",
                    hovertemplate="%{label}: %{percent:.2%}<extra></extra>",
                    sort=False
                )
                fig.update_layout(
                    height=300,
                    margin=dict(l=10, r=10, t=15, b=10),
                    showlegend=True,
                    legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(family="DM Sans", color="#425466")
                )
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    config={"displayModeBar": False}
                )

                st.markdown(
                    """
                    <div style="background:#FFFFFF;border:1px solid #E2EAF0;
                                border-radius:12px;padding:14px 16px;">
                        <div style="font-size:12px;font-weight:800;color:#17324A;
                                    margin-bottom:7px;">How to read this result</div>
                        <div style="font-size:13px;line-height:1.6;color:#526579;">
                            The model selects the class with the higher estimated probability.
                            This application uses a 50% decision threshold for the binary
                            classification shown here.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("### Recommended operational action")
            st.info(recommended_action)

            with st.expander("View order information used for this prediction"):
                summary_fields = [
                    "customer_city", "product_weight_kg", "customer_segment",
                    "order_priority", "package_size", "product_category",
                    "account_age_months", "order_value_band", "payment_method",
                    "promised_delivery_days", "order_date", "shipping_method",
                    "order_amount_hike_pct", "locker_distance_km",
                    "preferred_contact_channel", "estimated_monthly_spend_usd",
                    "origin_zone_code"
                ]
                available_summary_fields = [
                    field for field in summary_fields if field in raw_data.columns
                ]
                summary = raw_data[available_summary_fields].iloc[0].to_frame(
                    name="Input value"
                )
                summary.index.name = "Order attribute"
                st.dataframe(summary, use_container_width=True)

            st.caption(
                "Important: probabilities are model estimates, not guarantees or measures "
                "of model confidence. The probability bands above are explanatory guidance "
                "only; they are not separately calibrated risk categories. A prediction should "
                "be considered alongside operational context."
            )

        except Exception as e:

            st.error(
                f"Prediction error: {e}"
            )

# ============================================================
# 9. RETURN PREDICTION PAGE
# ============================================================

if page == "Return Prediction":

    st.caption(
        "Complete the order profile below to calculate the model-estimated probability of a return."
    )

    prediction_form()

# ============================================================
# 10. BATCH PREDICTION PAGE
# ============================================================

if page == "Batch Prediction":

    st.subheader("Assess multiple orders")

    st.write(
        "Upload a CSV containing the required order features. The application will validate the columns, score each record, and prepare a downloadable results file."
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

    st.subheader("Evaluation summary")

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

    st.subheader("Most influential input features")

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

    st.subheader("Model specification")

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

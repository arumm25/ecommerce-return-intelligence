
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import __main__
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
import __main__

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
# FINAL CLEANING FUNCTION - RANDOM FOREST MODEL
# ============================================================

def clean_features_final(data):
    data = data.copy()

    placeholders = [
        "", "?", "-", "tidak diisi",
        "na", "n/a", "nan", "none", "null"
    ]

    text_columns = data.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    for col in text_columns:
        data[col] = data[col].map(
            lambda value: value.strip().lower()
            if isinstance(value, str) else value
        )
        data[col] = data[col].replace(placeholders, np.nan)

    numeric_columns = [
        "product_weight_kg",
        "promised_delivery_days",
        "account_age_months",
        "order_amount_hike_pct",
        "locker_distance_km",
        "estimated_monthly_spend_usd"
    ]

    for col in numeric_columns:
        if col in data.columns:
            if col == "account_age_months":
                age = (
                    data[col].astype("string")
                    .str.replace(r"\s*months$", "", regex=True)
                )
                age = age.replace({"<1": "0.5", ">20": "21"})
                data[col] = pd.to_numeric(age, errors="coerce")
            else:
                data[col] = pd.to_numeric(data[col], errors="coerce")

    if "order_value_band" in data.columns:
        data["order_value_band"] = data["order_value_band"].replace(
            {"oct-49": "10-49"}
        )

    if "order_date" in data.columns:
        dates = pd.to_datetime(
            data["order_date"], format="mixed", errors="coerce"
        )
        data["order_month"] = dates.dt.month.astype(float)
        data["order_dayofweek"] = dates.dt.dayofweek.astype(float)
        data = data.drop(columns=["order_date"])

    invalid_rules = {
        "product_weight_kg": lambda x: x <= 0,
        "promised_delivery_days": lambda x: x < 0,
        "locker_distance_km": lambda x: x < 0,
        "estimated_monthly_spend_usd": lambda x: x < 0
    }

    for col, condition in invalid_rules.items():
        if col in data.columns:
            data.loc[condition(data[col]), col] = np.nan

    return data


# The serialized pipeline may resolve the function from __main__.
__main__.clean_features_final = clean_features_final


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

        # Terima format tanggal dari form aplikasi (MM/DD/YYYY) maupun
        # CSV umum (YYYY-MM-DD). Parsing dilakukan di dalam pipeline,
        # sehingga alur preprocessing tetap satu kali dan konsisten.
        order_dates = pd.to_datetime(
            data["order_date"],
            format="mixed",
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

# Compatibility alias for older serialized objects, if referenced.
__main__.clean_features = clean_features


# 3. MODEL LOADING
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model" / "best_return_prediction_model.pkl"

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"File model tidak ditemukan: {MODEL_PATH}. "
            "Pastikan model berada di folder Model."
        )

    bundle = joblib.load(MODEL_PATH)

    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("Format paket model tidak valid.")

    feature_key = (
        "features" if "features" in bundle
        else "input_features" if "input_features" in bundle
        else None
    )
    if feature_key is None:
        raise ValueError(
            "Paket model tidak memiliki key 'features' atau 'input_features'."
        )

    bundle["_resolved_features"] = list(bundle[feature_key])
    bundle["_resolved_threshold"] = float(bundle.get("threshold", 0.46))

    if not 0 < bundle["_resolved_threshold"] < 1:
        raise ValueError("Threshold model harus berada di antara 0 dan 1.")

    return bundle


try:
    bundle = load_model()
    model = bundle["model"]
    input_features = bundle["_resolved_features"]
    threshold = bundle["_resolved_threshold"]

    performance = bundle.get("performance", {
        "accuracy": 0.8224,
        "precision": 0.6434,
        "recall": 0.6496,
        "f1_score": 0.6465,
        "roc_auc": 0.8391
    })

    feature_importance = pd.DataFrame(
        bundle.get("feature_importance", [])
    )
    if feature_importance.empty:
        feature_importance = pd.DataFrame(
            columns=["Feature", "Importance Mean", "Importance Std"]
        )

    if not hasattr(model, "predict_proba"):
        raise TypeError("Model harus mendukung predict_proba().")

    model_classes = list(getattr(model, "classes_", []))
    if 1 not in model_classes or 0 not in model_classes:
        raise ValueError(
            f"Label kelas model tidak sesuai. Ditemukan: {model_classes}."
        )

    RETURN_CLASS_INDEX = model_classes.index(1)
    NO_RETURN_CLASS_INDEX = model_classes.index(0)

except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# 5. NAVIGATION & PAGE IDENTITY
# ============================================================

NAV_ITEMS = {
    "Ringkasan": "Dashboard",
    "Prediksi Satu Pesanan": "Return Prediction",
    "Prediksi Banyak Pesanan": "Batch Prediction",
    "Evaluasi Model": "Model Insights",
    "Informasi Model": "Model Information",
}

NAV_DESCRIPTIONS = {
    "Dashboard": "Ringkasan kualitas model dan faktor yang berkaitan dengan risiko retur.",
    "Return Prediction": "Analisis satu pesanan berdasarkan informasi pelanggan, produk, pembayaran, dan pengiriman.",
    "Batch Prediction": "Analisis banyak pesanan dari file CSV dan unduh hasil prediksinya.",
    "Model Insights": "Tinjau metrik evaluasi dan fitur yang paling berpengaruh terhadap prediksi.",
    "Model Information": "Pelajari algoritma, alur prapemrosesan, dan keterbatasan model.",
}

PAGE_HEADERS = {
    "Dashboard": (
        "ANALISIS RETUR",
        "Ringkasan risiko retur",
        "Pantau kualitas model dan kenali faktor yang berkaitan dengan kemungkinan retur pesanan."
    ),
    "Return Prediction": (
        "ANALISIS PESANAN",
        "Prediksi satu pesanan",
        "Masukkan data pesanan untuk memperoleh estimasi kemungkinan retur beserta penjelasan hasilnya."
    ),
    "Batch Prediction": (
        "ANALISIS BANYAK PESANAN",
        "Prediksi banyak pesanan",
        "Unggah file CSV untuk menganalisis beberapa pesanan sekaligus dan mengunduh hasilnya."
    ),
    "Model Insights": (
        "EVALUASI MODEL",
        "Evaluasi kinerja model",
        "Pelajari hasil pengujian model dan fitur yang paling berpengaruh dalam proses prediksi."
    ),
    "Model Information": (
        "INFORMASI TEKNIS",
        "Dokumentasi model",
        "Pelajari algoritma terpilih, algoritma penyusunnya, dan alur kerja prediksi."
    ),
}

st.sidebar.markdown(
    '''
    <div class="brand-lockup">
        <div class="brand-symbol">RI</div>
        <div class="brand-copy">
            <div class="brand-name">RETURN INTELLIGENCE</div>
            <div class="brand-caption">Analisis Risiko Retur E-Commerce</div>
        </div>
    </div>
    <div class="sidebar-section-label">MENU UTAMA</div>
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

PAGE_DISPLAY_NAMES = {
    "Dashboard": "Ringkasan",
    "Return Prediction": "Prediksi Satu Pesanan",
    "Batch Prediction": "Prediksi Banyak Pesanan",
    "Model Insights": "Evaluasi Model",
    "Model Information": "Informasi Model"
}

st.sidebar.markdown(
    f'''
    <div class="nav-context">
        <div class="nav-context-label">HALAMAN AKTIF</div>
        <div class="nav-context-title">{PAGE_DISPLAY_NAMES[page]}</div>
        <div class="nav-context-copy">{NAV_DESCRIPTIONS[page]}</div>
    </div>
    <div class="sidebar-system">
        <div class="system-heading">STATUS MODEL <span class="system-live">● AKTIF</span></div>
        <div class="system-model">Random Forest Classifier</div>
        <div class="system-meta">500 decision trees · Ensemble learning</div>
        <div class="system-version">Versi 2.1</div>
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

FEATURE_LABELS_ID = {
    "customer_city": "Kota pelanggan",
    "product_weight_kg": "Berat produk (kg)",
    "customer_segment": "Segmen pelanggan",
    "order_priority": "Prioritas pesanan",
    "package_size": "Ukuran paket",
    "product_category": "Kategori produk",
    "account_age_months": "Usia akun (bulan)",
    "order_value_band": "Rentang nilai pesanan",
    "payment_method": "Metode pembayaran",
    "promised_delivery_days": "Batas waktu pengiriman yang dijanjikan (hari)",
    "order_date": "Tanggal pesanan",
    "order_month": "Bulan pesanan",
    "order_dayofweek": "Hari pesanan",
    "shipping_method": "Metode pengiriman",
    "order_amount_hike_pct": "Persentase kenaikan nilai pesanan (%)",
    "locker_distance_km": "Jarak ke loker (km)",
    "preferred_contact_channel": "Saluran komunikasi pilihan",
    "estimated_monthly_spend_usd": "Estimasi belanja bulanan (USD)",
    "origin_zone_code": "Zona asal pengiriman"
}

if page == "Dashboard":

    st.markdown('<div class="hero-panel"><div class="hero-kicker">RINGKASAN PENDUKUNG KEPUTUSAN</div><div class="hero-title">Pahami faktor yang berkaitan dengan retur pesanan.</div><div class="hero-copy">Pantau hasil evaluasi model, kenali faktor prediksi yang paling berpengaruh, dan mulai analisis satu pesanan maupun banyak pesanan.</div></div>', unsafe_allow_html=True)
    st.subheader("Ringkasan performa model")
    st.caption("Metrik berikut merangkum kinerja model pada data pengujian yang tidak digunakan saat pelatihan.")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("Akurasi", performance["accuracy"]),
        ("Presisi", performance["precision"]),
        ("Sensitivitas (Recall)", performance["recall"]),
        ("Skor F1", performance["f1_score"])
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
                    <div class="metric-note">Hasil pada data pengujian</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("")

    left, right = st.columns(2)

    with left:

        st.markdown("### Profil performa model")
        st.caption("Perbandingan empat metrik evaluasi model.")

        metric_df = pd.DataFrame({
            "Metrik": [
                "Akurasi",
                "Presisi",
                "Sensitivitas (Recall)",
                "Skor F1"
            ],
            "Skor": [
                performance["accuracy"],
                performance["precision"],
                performance["recall"],
                performance["f1_score"]
            ]
        })

        fig = px.bar(
            metric_df,
            x="Metrik",
            y="Skor",
            text=metric_df["Skor"].map(
                lambda x: f"{x:.2%}"
            ),
            color="Skor",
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

        st.markdown("### Fitur paling berpengaruh")
        st.caption("Fitur dengan nilai kepentingan tertinggi pada model. Nama fitur ditampilkan dalam Bahasa Indonesia jika tersedia.")

        top_features = feature_importance.sort_values(
            "Importance Mean",
            ascending=True
        ).tail(10).copy()
        top_features["Nama fitur"] = top_features["Feature"].map(
            lambda value: FEATURE_LABELS_ID.get(value, value)
        )

        fig = px.bar(
            top_features,
            x="Importance Mean",
            y="Nama fitur",
            orientation="h",
            color="Importance Mean",
            color_continuous_scale="Teal"
        )

        fig.update_layout(
            xaxis_title="Nilai kepentingan fitur",
            yaxis_title="Fitur",
            coloraxis_colorbar_title="Kepentingan",
            plot_bgcolor="white",
            paper_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )
        if "origin_zone_code" in feature_importance.get("Feature", pd.Series(dtype=str)).values:
            st.caption(
                "Zona asal pengiriman merupakan fitur penting yang digunakan model. "
                "Pada formulir saat ini nilainya tidak dimasukkan secara manual dan "
                "akan ditangani melalui imputasi. Untuk penggunaan operasional, "
                "sebaiknya nilai zona dihubungkan dari sistem logistik."
            )

    st.markdown('<div class="panel-heading">Mulai gunakan aplikasi</div>', unsafe_allow_html=True)
    guide_cols = st.columns(3)
    guide_items = [
        ("01", "Prediksi satu pesanan", "Masukkan informasi pelanggan, produk, dan pengiriman untuk memperkirakan kemungkinan retur."),
        ("02", "Prediksi banyak pesanan", "Unggah file CSV untuk memprediksi beberapa pesanan sekaligus dan mengunduh hasilnya."),
        ("03", "Tinjau kualitas model", "Pelajari metrik evaluasi dan tingkat kepentingan fitur untuk memahami kinerja model.")
    ]
    for guide_col, (number, title, description) in zip(guide_cols, guide_items):
        with guide_col:
            st.markdown(f'<div class="section-card" style="min-height:142px"><div style="color:#0F9D91;font-size:11px;font-weight:800;letter-spacing:.12em">{number}</div><div class="panel-heading" style="margin-top:8px">{title}</div><div class="panel-description" style="margin-top:7px;margin-bottom:0">{description}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="info-strip">Catatan: metrik model menggambarkan kinerja pada data evaluasi. Hasil prediksi merupakan estimasi dan perlu dipertimbangkan bersama kondisi operasional.</div>', unsafe_allow_html=True)

# ============================================================
# 8. INPUT FORM
# ============================================================

CATEGORY_LABELS_ID = {
    "consumer": "Konsumen",
    "enterprise": "Perusahaan",
    "premium": "Premium",
    "small business": "Usaha kecil",
    "low": "Rendah",
    "normal": "Normal",
    "high": "Tinggi",
    "urgent": "Mendesak",
    "small": "Kecil",
    "medium": "Sedang",
    "large": "Besar",
    "oversized": "Sangat besar",
    "automotive": "Otomotif",
    "beauty": "Kecantikan",
    "books": "Buku",
    "electronics": "Elektronik",
    "fashion": "Fashion",
    "grocery": "Kebutuhan sehari-hari",
    "health & personal care": "Kesehatan dan perawatan diri",
    "home & kitchen": "Rumah tangga dan dapur",
    "office supplies": "Perlengkapan kantor",
    "pet supplies": "Perlengkapan hewan peliharaan",
    "sports & fitness": "Olahraga dan kebugaran",
    "toys": "Mainan",
    "bank transfer": "Transfer bank",
    "cash on delivery": "Bayar di tempat",
    "credit card": "Kartu kredit",
    "debit card": "Kartu debit",
    "digital wallet": "Dompet digital",
    "paypal": "PayPal",
    "economy": "Ekonomis",
    "express": "Ekspres",
    "international": "Internasional",
    "same day": "Hari yang sama",
    "standard": "Standar",
    "app push": "Notifikasi aplikasi",
    "email": "Email",
    "phone": "Telepon",
    "sms": "SMS"
}

def display_category_id(value):
    return CATEGORY_LABELS_ID.get(value, value)

def prediction_form():

    st.subheader("Informasi pesanan")
    st.caption("Lengkapi informasi pesanan berikut. Model akan memproses data menggunakan alur prapemrosesan yang sama seperti saat pelatihan.")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:

            customer_city = st.text_input(
                "Kota pelanggan",
                "Jakarta"
            )

            product_weight_kg = st.number_input(
                "Berat produk (kg)",
                min_value=0.0,
                value=1.0
            )

            customer_segment = st.selectbox(
                "Segmen pelanggan",
                [
                    "consumer",
                    "enterprise",
                    "premium",
                    "small business"
                ],
                format_func=display_category_id
            )

            order_priority = st.selectbox(
                "Prioritas pesanan",
                [
                    "low",
                    "normal",
                    "high",
                    "urgent"
                ],
                format_func=display_category_id
            )

            package_size = st.selectbox(
                "Ukuran paket",
                [
                    "small",
                    "medium",
                    "large",
                    "oversized"
                ],
                format_func=display_category_id
            )

            product_category = st.selectbox(
                "Kategori produk",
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
                ],
                format_func=display_category_id
            )

            account_age_months = st.number_input(
                "Lama akun pelanggan (bulan)",
                min_value=0.0,
                value=12.0,
                help="Lama waktu sejak akun pelanggan dibuat hingga tanggal pesanan. Contoh: 12 berarti akun telah aktif selama 12 bulan."
            )

            order_value_band = st.selectbox(
                "Kelompok nilai pesanan",
                [
                    "10-49",
                    "50-99",
                    "100-499",
                    "500-999",
                    "1000+"
                ],
                help="Pilih kelompok nilai transaksi yang sesuai. Angka pada pilihan mengikuti kategori yang digunakan dalam dataset pelatihan."
            )

        with col2:

            promised_delivery_days = st.number_input(
                "Batas waktu pengiriman yang dijanjikan (hari)",
                min_value=0.0,
                value=5.0
            )

            order_date = st.date_input(
                "Tanggal pesanan"
            )

            shipping_method = st.selectbox(
                "Metode pengiriman",
                [
                    "economy",
                    "express",
                    "international",
                    "same day",
                    "standard"
                ],
                format_func=display_category_id
            )

            order_amount_hike_pct = st.number_input(
                "Persentase kenaikan nilai pesanan (%)",
                value=15.0
            )

            locker_distance_km = st.number_input(
                "Jarak ke loker (km)",
                min_value=0.0,
                value=3.0
            )

            preferred_contact_channel = st.selectbox(
                "Saluran komunikasi pilihan pelanggan",
                [
                    "app push",
                    "email",
                    "phone",
                    "sms"
                ],
                format_func=display_category_id,
                help="Saluran yang biasa dipilih pelanggan untuk menerima informasi atau pemberitahuan."
            )

            estimated_monthly_spend_usd = st.number_input(
                "Perkiraan belanja pelanggan per bulan (USD)",
                min_value=0.0,
                value=300.0,
                help="Perkiraan total belanja pelanggan dalam satu bulan. Masukkan dalam USD sesuai satuan pada dataset pelatihan; jika sumber data dalam rupiah, konversikan terlebih dahulu."
            )

            payment_method = st.selectbox(
                "Metode pembayaran",
                [
                    "bank transfer",
                    "cash on delivery",
                    "credit card",
                    "debit card",
                    "digital wallet",
                    "paypal"
                ],
                format_func=display_category_id
            )

            # Kode zona asal merupakan atribut sistem logistik, bukan informasi
            # yang realistis untuk diminta dari pengguna umum. Nilai kosong akan
            # ditangani oleh imputasi kategorikal yang sudah dilatih di dalam pipeline.
            origin_zone_code = np.nan

        if "origin_zone_code" in input_features:
            st.warning(
                "Zona asal pengiriman merupakan data internal logistik dan tidak diisi "
                "secara manual pada formulir ini. Pipeline akan melakukan imputasi, "
                "tetapi fitur ini termasuk salah satu fitur penting model. Karena itu, "
                "hasil prediksi dapat kurang representatif apabila data zona sebenarnya tersedia "
                "di sistem operasional tetapi tidak diteruskan ke aplikasi."
            )

        submitted = st.form_submit_button(
            "Proses prediksi pesanan",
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
            "estimated_monthly_spend_usd": estimated_monthly_spend_usd
        }])

        if "origin_zone_code" in input_features:
            raw_data["origin_zone_code"] = origin_zone_code

        try:

            # Pipeline performs cleaning internally.
            model_input = raw_data.reindex(
                columns=input_features
            )

            if list(model_input.columns) != input_features:
                raise ValueError("Urutan fitur input tidak sesuai dengan skema model.")

            probability = model.predict_proba(
                model_input
            )[0]

            return_probability = float(
                probability[RETURN_CLASS_INDEX]
            )

            prediction = int(
                return_probability >= threshold
            )

            st.markdown("---")
            st.markdown("## Hasil analisis prediksi")
            st.caption(
                "Hasil berikut menampilkan klasifikasi model beserta probabilitas estimasi untuk setiap kemungkinan. "
                ""
            )

            no_return_probability = float(probability[NO_RETURN_CLASS_INDEX])
            return_probability = float(probability[RETURN_CLASS_INDEX])

            # Probability bands are descriptive guidance for users, not model confidence
            # scores and not separately calibrated business-risk categories.
            if return_probability < 0.30:
                risk_band = "KEMUNGKINAN RETUR RENDAH"
                risk_color = "#13856D"
                interpretation = (
                    "Model memperkirakan kemungkinan retur relatif rendah. "
                    "Hasil klasifikasi menunjukkan tidak retur karena probabilitas berada di bawah ambang 50%."
                )
                recommended_action = (
                    "Lanjutkan proses pemenuhan pesanan seperti biasa. Pantau pengiriman "
                    "secara rutin dan terapkan prosedur layanan pelanggan standar."
                )
            elif return_probability < 0.60:
                risk_band = "KEMUNGKINAN RETUR SEDANG"
                risk_color = "#B7791F"
                interpretation = (
                    "Kemungkinan retur tetap perlu diperhatikan, tetapi probabilitasnya masih di bawah "
                    "atau mendekati threshold klasifikasi model sebesar 46%. Tinjau informasi pesanan "
                    "sebelum mengambil tindakan khusus."
                )
                recommended_action = (
                    "Pantau perkembangan pengiriman dan periksa kembali ketepatan informasi pesanan, "
                    "pembayaran, serta pengiriman. Hindari menunda "
                    "atau membatalkan pesanan secara otomatis."
                )
            elif return_probability < 0.80:
                risk_band = "KEMUNGKINAN RETUR MENINGKAT"
                risk_color = "#C05621"
                interpretation = (
                    "Model memperkirakan kemungkinan retur lebih tinggi. Hasil ini dapat digunakan "
                    "sebagai sinyal untuk memprioritaskan pemeriksaan, bukan sebagai kepastian."
                )
                recommended_action = (
                    "Prioritaskan pemeriksaan informasi pesanan. Jika diperlukan, "
                    "konfirmasikan informasi pengiriman dan berikan dukungan proaktif kepada pelanggan."
                )
            else:
                risk_band = "KEMUNGKINAN RETUR TINGGI"
                risk_color = "#B8323A"
                interpretation = (
                    "Model memperkirakan kemungkinan retur tinggi. Jadikan hasil ini prioritas "
                    "untuk ditinjau, dengan tetap mengikuti prosedur layanan dan pemenuhan pesanan."
                )
                recommended_action = (
                    "Periksa kembali alamat, produk, pembayaran, dan informasi pengiriman. "
                    "Hubungi pelanggan secara proaktif jika sesuai dengan prosedur operasional."
                )

            if prediction == 1:
                decision_label = "DIPREDIKSI RETUR"
                decision_color = "#B8323A"
                decision_background = "#FFF1F0"
                decision_explanation = (
                    "Model mengklasifikasikan pesanan sebagai berpotensi retur karena probabilitas retur "
                    "mencapai atau melebihi threshold keputusan 46%."
                )
            else:
                decision_label = "DIPREDIKSI TIDAK RETUR"
                decision_color = "#13795B"
                decision_background = "#EAF7F1"
                decision_explanation = (
                    "Model mengklasifikasikan pesanan sebagai tidak retur karena probabilitas retur "
                    "berada di bawah threshold keputusan 46%."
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
                            KEPUTUSAN MODEL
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
                        "Probabilitas retur",
                        f"{return_probability:.2%}"
                    )
                with metric_no_return:
                    st.metric(
                        "Probabilitas tidak retur",
                        f"{no_return_probability:.2%}"
                    )

                st.markdown(
                    f"""
                    <div style="background:#FFFFFF;border:1px solid #E2EAF0;
                                border-radius:12px;padding:15px 17px;margin-top:8px;">
                        <div style="font-size:11px;font-weight:800;letter-spacing:.1em;
                                    color:#718096;">INTERPRETASI PROBABILITAS</div>
                        <div style="font-size:16px;font-weight:800;color:{risk_color};
                                    margin-top:6px;">{risk_band}</div>
                        <div style="font-size:14px;line-height:1.65;color:#425466;
                                    margin-top:7px;">{interpretation}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            with result_right:
                st.markdown("### Distribusi probabilitas")
                probability_df = pd.DataFrame({
                    "Hasil": ["Tidak retur", "Retur"],
                    "Probabilitas": [no_return_probability, return_probability]
                })

                fig = px.pie(
                    probability_df,
                    names="Hasil",
                    values="Probabilitas",
                    hole=0.62,
                    color="Hasil",
                    color_discrete_map={
                        "Tidak retur": "#1D5F83",
                        "Retur": "#21A99A"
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
                                    margin-bottom:7px;">Cara membaca hasil</div>
                        <div style="font-size:13px;line-height:1.6;color:#526579;">
                            Model memilih kategori dengan probabilitas estimasi yang lebih tinggi.
                            Klasifikasi dua kategori pada aplikasi ini menggunakan threshold keputusan 46%.
                            Probabilitas merupakan estimasi model, bukan jaminan hasil aktual.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            st.markdown("### Rekomendasi tindakan operasional")
            st.info(recommended_action)

            with st.expander("Lihat informasi pesanan yang digunakan dalam prediksi"):
                summary_fields = [
                    "customer_city", "product_weight_kg", "customer_segment",
                    "order_priority", "package_size", "product_category",
                    "account_age_months", "order_value_band", "payment_method",
                    "promised_delivery_days", "order_date", "shipping_method",
                    "order_amount_hike_pct", "locker_distance_km",
                    "preferred_contact_channel", "estimated_monthly_spend_usd",
                ]
                available_summary_fields = [
                    field for field in summary_fields if field in raw_data.columns
                ]
                summary = raw_data[available_summary_fields].iloc[0].to_frame(
                    name="Nilai input"
                )
                summary.index.name = "Atribut pesanan"
                summary.index = [
                    {
                        "customer_city": "Kota pelanggan",
                        "product_weight_kg": "Berat produk (kg)",
                        "customer_segment": "Segmen pelanggan",
                        "order_priority": "Prioritas pesanan",
                        "package_size": "Ukuran paket",
                        "product_category": "Kategori produk",
                        "account_age_months": "Usia akun (bulan)",
                        "order_value_band": "Rentang nilai pesanan",
                        "payment_method": "Metode pembayaran",
                        "promised_delivery_days": "Batas waktu pengiriman yang dijanjikan (hari)",
                        "order_date": "Tanggal pesanan",
                        "shipping_method": "Metode pengiriman",
                        "order_amount_hike_pct": "Persentase kenaikan nilai pesanan (%)",
                        "locker_distance_km": "Jarak ke loker (km)",
                        "preferred_contact_channel": "Saluran komunikasi pilihan",
                        "estimated_monthly_spend_usd": "Estimasi belanja bulanan (USD)",
                    }.get(field, field) for field in summary.index
                ]
                st.dataframe(summary, use_container_width=True)
                if "origin_zone_code" in input_features:
                    st.caption(
                        "Zona asal pengiriman tidak dimasukkan secara manual dan "
                        "ditangani oleh pipeline imputasi model."
                    )

            st.caption(
                "Penting: probabilitas merupakan estimasi model, bukan jaminan atau ukuran "
                "tingkat keyakinan model. Kategori probabilitas di atas hanya merupakan panduan penjelasan "
                "dan bukan kategori risiko yang dikalibrasi secara terpisah. Hasil prediksi perlu "
                "dipertimbangkan bersama kondisi operasional."
            )

        except Exception as e:

            st.error(
                f"Prediksi gagal diproses: {e}"
            )

# ============================================================
# 9. RETURN PREDICTION PAGE
# ============================================================

if page == "Return Prediction":

    st.caption(
        "Lengkapi informasi pesanan untuk menghitung estimasi probabilitas retur dari model."
    )

    prediction_form()

# ============================================================
# 10. BATCH PREDICTION PAGE
# ============================================================

if page == "Batch Prediction":

    st.subheader("Prediksi beberapa pesanan sekaligus")

    st.write(
        "Unggah file CSV berisi data pesanan. Aplikasi memeriksa kolom wajib, memproses setiap baris, lalu menyediakan hasil prediksi untuk diunduh. Kolom zona asal pengiriman bersifat opsional."
    )

    uploaded_file = st.file_uploader(
        "Unggah data pesanan (CSV)",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            batch_data = pd.read_csv(uploaded_file, encoding="utf-8-sig")

            if batch_data.empty:
                st.error("File CSV tidak memiliki baris data untuk diprediksi.")
                st.stop()

            if batch_data.columns.duplicated().any():
                duplicated = batch_data.columns[batch_data.columns.duplicated()].tolist()
                st.error(f"File CSV memiliki nama kolom duplikat: {duplicated}")
                st.stop()

            st.write("Pratinjau data yang diunggah")

            st.dataframe(
                batch_data.head(),
                use_container_width=True
            )

            if st.button("Jalankan prediksi massal"):

                # origin_zone_code merupakan atribut logistik yang tidak wajib
                # dimasukkan pengguna. Kolom lain tetap wajib agar prediksi valid.
                optional_columns = {"origin_zone_code"}
                missing_columns = [
                    col for col in input_features
                    if col not in batch_data.columns and col not in optional_columns
                ]

                if missing_columns:
                    missing_labels = [
                        FEATURE_LABELS_ID.get(col, col) for col in missing_columns
                    ]
                    st.error(
                        f"Kolom wajib belum tersedia pada file CSV: {missing_labels}. "
                        "Pastikan nama kolom pada file sesuai dengan template dataset/model."
                    )
                    st.stop()

                # Tambahkan kolom opsional sebagai nilai kosong. Pipeline terlatih
                # akan menangani nilai tersebut melalui imputasi kategorikal.
                model_input = batch_data.reindex(columns=input_features)
                if "origin_zone_code" in input_features and "origin_zone_code" not in batch_data.columns:
                    model_input["origin_zone_code"] = np.nan

                if "order_date" in input_features:
                    parsed_dates = pd.to_datetime(
                        model_input["order_date"],
                        format="mixed",
                        errors="coerce"
                    )
                    invalid_dates = int(parsed_dates.isna().sum())
                    if invalid_dates:
                        st.error(
                            f"Ditemukan {invalid_dates} tanggal pesanan kosong/tidak valid. "
                            "Perbaiki kolom order_date menggunakan format tanggal yang valid "
                            "(contoh: 2027-01-02 atau 01/02/2027), lalu unggah kembali."
                        )
                        st.stop()

                if "origin_zone_code" in input_features and "origin_zone_code" not in batch_data.columns:
                    st.warning(
                        "Kolom zona asal pengiriman tidak ditemukan. Pipeline akan "
                        "mengisi nilai kosong sesuai strategi imputasi saat pelatihan. "
                        "Perlu diperhatikan bahwa fitur ini termasuk fitur penting model, "
                        "sehingga hasil prediksi tanpa data zona dapat kurang representatif."
                    )

                probabilities = model.predict_proba(
                    model_input
                )[:, RETURN_CLASS_INDEX]

                predictions = (
                    probabilities >= threshold
                ).astype(int)

                results = batch_data.copy()

                results["Hasil Prediksi (Kode)"] = predictions

                results["Kategori Prediksi"] = [
                    "Retur" if value == 1 else "Tidak retur"
                    for value in predictions
                ]

                results["Probabilitas Retur (%)"] = probabilities * 100

                st.success(
                    f"Prediksi berhasil diproses untuk {len(results):,} pesanan."
                )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "Unduh hasil prediksi",
                    csv,
                    "hasil_prediksi_retur.csv",
                    "text/csv"
                )

        except Exception as e:

            st.error(
                f"Prediksi massal gagal diproses: {e}"
            )

# ============================================================
# 11. MODEL PERFORMANCE PAGE
# ============================================================

if page == "Model Insights":

    st.subheader("Hasil evaluasi pada data pengujian")
    st.caption("Nilai berikut dihitung pada data pengujian terpisah dan menggambarkan kinerja model, bukan jaminan ketepatan untuk setiap pesanan.")

    metrics_df = pd.DataFrame({
        "Metrik": [
            "Akurasi",
            "Presisi",
            "Sensitivitas (Recall)",
            "Skor F1"
        ],
        "Nilai": [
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
    st.caption(
        "Akurasi mengukur ketepatan keseluruhan; presisi mengukur ketepatan prediksi retur; "
        "sensitivitas mengukur kemampuan menemukan kasus retur; skor F1 merangkum keseimbangan "
        "antara presisi dan sensitivitas."
    )

    st.subheader("Faktor yang paling berpengaruh terhadap prediksi")
    st.caption("Grafik menunjukkan tingkat kepentingan relatif fitur pada model. Nilai ini tidak menunjukkan hubungan sebab-akibat.")

    importance_sorted = feature_importance.sort_values(
        "Importance Mean",
        ascending=False
    ).copy()
    importance_sorted["Nama fitur"] = importance_sorted["Feature"].map(
        lambda value: FEATURE_LABELS_ID.get(value, value)
    )

    fig = px.bar(
        importance_sorted,
        x="Importance Mean",
        y="Nama fitur",
        orientation="h",
        color="Importance Mean",
        color_continuous_scale="Teal"
    )

    fig.update_layout(
        xaxis_title="Nilai kepentingan fitur",
        yaxis_title="Fitur",
        coloraxis_colorbar_title="Kepentingan",
        yaxis={"categoryorder": "total ascending"},
        plot_bgcolor="white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )
    st.caption(
        "Kepentingan fitur menunjukkan kontribusi relatif dalam model, bukan bukti bahwa "
        "fitur tersebut menyebabkan retur."
    )

# ============================================================
# 12. ABOUT MODEL PAGE
# ============================================================

if page == "Model Information":

    st.subheader("Spesifikasi dan cara kerja model")

    st.markdown("""
    ### Sistem Prediksi Retur E-Commerce

    Aplikasi ini memperkirakan kemungkinan suatu pesanan mengalami retur berdasarkan
    karakteristik pelanggan, produk, transaksi, dan pengiriman. Hasilnya merupakan
    alat bantu analisis, bukan kepastian bahwa pelanggan akan melakukan retur.

    **Algoritma akhir: Random Forest Classifier**

    Random Forest Classifier menggabungkan hasil dari beberapa algoritma dasar untuk
    menghasilkan satu keputusan prediksi. Sistem ini menggunakan metode *soft voting*,
    yaitu menggabungkan probabilitas yang dihasilkan setiap algoritma.

    **Algoritma penyusun**

    - **Logistic Regression** — memperkirakan peluang suatu pesanan masuk ke salah satu kelas.
    - **K-Nearest Neighbors (KNN)** — menentukan kelas berdasarkan kemiripan dengan data pesanan lain.
    - **Decision Tree** — menghasilkan keputusan melalui serangkaian aturan berdasarkan fitur pesanan.

    Nama algoritma tetap menggunakan istilah resmi berbahasa Inggris agar sesuai
    dengan nomenklatur ilmiah dan implementasi pada pustaka machine learning.

    **Skenario pengembangan:** Hyperparameter Tuning.

    **Tahapan prapemrosesan data**

    1. Pembersihan dan penyesuaian format data.
    2. Penanganan nilai yang hilang melalui imputasi.
    3. Penanganan pencilan menggunakan metode IQR.
    4. Imputasi fitur numerik menggunakan median.
    5. Imputasi fitur kategorikal menggunakan modus.
    6. Pengubahan fitur kategorikal menggunakan Ordinal Encoding.

    **Metrik evaluasi**

    - **Akurasi** — proporsi seluruh prediksi yang benar.
    - **Presisi** — ketepatan prediksi pada pesanan yang diklasifikasikan retur.
    - **Sensitivitas (Recall)** — kemampuan model menemukan pesanan yang benar-benar retur.
    - **Skor F1** — keseimbangan antara presisi dan sensitivitas.

    **Threshold klasifikasi:** 46%. Pesanan diklasifikasikan sebagai retur apabila
    probabilitas retur mencapai atau melebihi ambang tersebut.
    """)

    st.info(
        f"Model menggunakan {len(input_features)} fitur. Atribut zona asal pengiriman "
        "merupakan data sistem logistik; jika tidak tersedia pada input, nilai kosong "
        "ditangani oleh tahap imputasi dalam pipeline model."
        if "origin_zone_code" in input_features
        else f"Model menggunakan {len(input_features)} fitur input."
    )

# ============================================================
# 13. FOOTER
# ============================================================

st.divider()

st.markdown('<div class="footer">RETURN INTELLIGENCE · SISTEM PREDIKSI RETUR E-COMMERCE<br>Proyek Capstone Machine Learning · Random Forest v2.1</div>', unsafe_allow_html=True)

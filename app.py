import io
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI Cyberattack Detection System", page_icon="🛡️", layout="wide")

BASE_DIR = Path(__file__).parent

st.markdown(
    """
    <style>
    .banner {
        background: linear-gradient(90deg, #0B1220 0%, #12304F 60%, #00E5FF22 100%);
        border: 1px solid #00E5FF55; border-radius: 12px;
        padding: 24px 28px; margin-bottom: 20px;
    }
    .banner h1 { margin: 0; color: #00E5FF; font-size: 2rem; }
    .banner p  { margin: 6px 0 0 0; color: #B8C4D9; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---- HELPERS START (no Streamlit code in this block) -------------------------

NSL_KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]


def read_table(raw: bytes) -> pd.DataFrame:
    """Read an uploaded CSV/TXT. Handles commas or tabs, and NSL-KDD files with no header row."""
    head = raw[:5000].decode("utf-8", errors="ignore")
    lines = head.splitlines()
    first_line = lines[0] if lines else ""
    sep = "\t" if first_line.count("\t") > first_line.count(",") else ","
    df = pd.read_csv(io.BytesIO(raw), sep=sep)

    # NSL-KDD files (KDDTrain+.txt / KDDTest+.txt) have no header row. Then the
    # "column names" pandas found are really the first row of numbers.
    if len(df.columns) in (42, 43):
        try:
            float(str(df.columns[0]))
            no_header = True
        except ValueError:
            no_header = False
        if no_header:
            df = pd.read_csv(io.BytesIO(raw), sep=sep, header=None)
            df.columns = NSL_KDD_COLUMNS[: len(df.columns)]
    return df


def to_binary(series: pd.Series) -> pd.Series:
    """normal/benign -> 0, any attack type -> 1 (same rule used in training)."""
    normal_names = {"normal", "benign", "0"}
    return (~series.astype(str).str.strip().str.lower().isin(normal_names)).astype(int)


def run_analysis(df: pd.DataFrame, model, info: dict):
    """Predict every row. Returns (results_df, missing_columns, eval_dict_or_None)."""
    feats = info["features"]
    missing = [c for c in feats if c not in df.columns]
    if missing:
        return None, missing, None

    X = df[feats].copy()
    for c in info.get("numeric", []):
        X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0)
    for c in info.get("categorical", []):
        X[c] = X[c].astype(str)

    pred = model.predict(X)
    prob = model.predict_proba(X)[:, 1]

    out = df.copy()
    out.insert(0, "prediction", ["Malicious" if p == 1 else "Normal" for p in pred])
    out.insert(1, "attack_probability", prob.round(4))

    evaluation = None
    if "label" in df.columns:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

        y_true = to_binary(df["label"])
        evaluation = {
            "accuracy": accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1_score": f1_score(y_true, pred, zero_division=0),
            "tn": int(((y_true == 0) & (pred == 0)).sum()),
            "fp": int(((y_true == 0) & (pred == 1)).sum()),
            "fn": int(((y_true == 1) & (pred == 0)).sum()),
            "tp": int(((y_true == 1) & (pred == 1)).sum()),
        }
    return out, [], evaluation


# ---- HELPERS END -------------------------------------------------------------


@st.cache_resource
def load_model():
    """Load model.pkl, features.json and metrics.json that sit next to app.py."""
    model_path = BASE_DIR / "model.pkl"
    feat_path = BASE_DIR / "features.json"
    metrics_path = BASE_DIR / "metrics.json"
    if not model_path.exists() or not feat_path.exists():
        return {"error": "model.pkl or features.json was not found next to app.py."}
    try:
        model = joblib.load(model_path)
        info = json.loads(feat_path.read_text())
        metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
        return {"model": model, "info": info, "metrics": metrics}
    except Exception as e:  # e.g. scikit-learn version mismatch
        return {"error": f"Could not load the model: {e}"}


for key, default in {
    "df": None,
    "filename": None,
    "upload_key": None,
    "results": None,
    "evaluation": None,
    "page": "🏠 Home",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

PAGES = ["🏠 Home", "📤 Upload Data", "📡 Network Traffic Analysis", "📊 Results"]


def go_to(page_name):
    st.session_state.page = page_name


def show_banner():
    st.markdown(
        """
        <div class="banner">
            <h1>🛡️ AI-Based Cyberattack Detection System</h1>
            <p>Machine-learning powered network traffic analysis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.sidebar.title("🛡️ CyberGuard")
st.sidebar.radio("Navigation", PAGES, key="page")
st.sidebar.markdown("---")
if st.session_state.filename:
    st.sidebar.success(f"Loaded: {st.session_state.filename}")
else:
    st.sidebar.info("No file uploaded yet")


def home_page():
    show_banner()
    st.subheader("About the Project")
    st.write(
        "This system detects cyberattacks in network traffic using a "
        "**Random Forest** machine learning model. Upload a file of "
        "network traffic and the system classifies each record as "
        "**normal** or **malicious**."
    )
    st.subheader("How it works")
    c1, c2, c3 = st.columns(3)
    c1.markdown("### 1️⃣ Upload\nUpload your network traffic CSV file.")
    c2.markdown("### 2️⃣ Analyze\nThe trained model examines every record.")
    c3.markdown("### 3️⃣ Review\nSee normal vs. malicious traffic and statistics.")
    st.markdown("---")
    st.button("📤 Get Started – Upload Data", on_click=go_to, args=("📤 Upload Data",), type="primary")


def upload_page():
    st.title("📤 Upload Network Traffic Data")
    st.write(
        "Upload a CSV or TXT file of network traffic records "
        "(NSL-KDD format, with or without a header row)."
    )
    uploaded = st.file_uploader("Choose a file", type=["csv", "txt"])

    if uploaded is not None:
        try:
            raw = uploaded.getvalue()
            df = read_table(raw)
            if df.empty:
                st.error("The file has no data rows. Please upload another file.")
                return
            new_key = (uploaded.name, len(raw))
            if st.session_state.upload_key != new_key:
                # A different file: clear any old results.
                st.session_state.results = None
                st.session_state.evaluation = None
                st.session_state.upload_key = new_key
            st.session_state.df = df
            st.session_state.filename = uploaded.name
            st.success(f"✅ '{uploaded.name}' uploaded successfully.")
        except pd.errors.EmptyDataError:
            st.error("❌ The file is empty. Please upload a valid CSV.")
            return
        except Exception as e:
            st.error(f"❌ Could not read this file: {e}")
            return

    if st.session_state.df is not None:
        df = st.session_state.df
        st.subheader("Data Preview (first 20 rows)")
        st.dataframe(df.head(20))
        c1, c2 = st.columns(2)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", len(df.columns))
        st.button("➡️ Go to Traffic Analysis", on_click=go_to, args=("📡 Network Traffic Analysis",), type="primary")


def analysis_page():
    st.title("📡 Network Traffic Analysis")
    df = st.session_state.df
    if df is None:
        st.warning("⚠️ No data yet. Please upload a file first.")
        st.button("Go to Upload", on_click=go_to, args=("📤 Upload Data",))
        return

    st.write(f"Dataset: **{st.session_state.filename}**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing Values", int(df.isna().sum().sum()))
    c4.metric("Numeric Columns", len(df.select_dtypes(include="number").columns))

    tab1, tab2, tab3 = st.tabs(["📋 Data", "🧾 Columns", "📈 Statistics"])
    with tab1:
        st.dataframe(df.head(50))
    with tab2:
        info_df = pd.DataFrame({
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Missing": df.isna().sum().values,
        })
        st.dataframe(info_df)
    with tab3:
        numeric = df.select_dtypes(include="number")
        if numeric.empty:
            st.info("No numeric columns to summarize.")
        else:
            st.dataframe(numeric.describe())

    st.markdown("---")
    loaded = load_model()
    if "error" in loaded:
        st.error(f"❌ {loaded['error']}")
        return

    if st.button("🔍 Analyze Traffic", type="primary"):
        with st.spinner("Analyzing traffic with the Random Forest model..."):
            try:
                results, missing, evaluation = run_analysis(df, loaded["model"], loaded["info"])
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
                return
        if missing:
            st.error(
                "❌ This file does not have the columns the model needs. "
                f"Missing {len(missing)} column(s): {', '.join(missing[:10])}"
                + (" ..." if len(missing) > 10 else "")
            )
            st.info(
                "Use a file in NSL-KDD format (41 feature columns). "
                "Extra columns such as 'label' and 'difficulty' are fine."
            )
            return
        st.session_state.results = results
        st.session_state.evaluation = evaluation
        st.success("✅ Analysis complete.")

    if st.session_state.results is not None:
        res = st.session_state.results
        n_mal = int((res["prediction"] == "Malicious").sum())
        st.write(f"Analyzed **{len(res):,}** records: **{n_mal:,}** malicious, **{len(res) - n_mal:,}** normal.")
        st.button("📊 View Results", on_click=go_to, args=("📊 Results",), type="primary")


def results_page():
    st.title("📊 Results")
    if st.session_state.df is None:
        st.warning("⚠️ Upload a file and run the analysis first.")
        return
    res = st.session_state.results
    if res is None:
        st.info("No analysis has been run yet. Go to Network Traffic Analysis and click 'Analyze Traffic'.")
        st.button("Go to Analysis", on_click=go_to, args=("📡 Network Traffic Analysis",))
        return

    total = len(res)
    n_mal = int((res["prediction"] == "Malicious").sum())
    n_norm = total - n_mal

    st.subheader("Traffic Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records Analyzed", f"{total:,}")
    c2.metric("Normal Traffic", f"{n_norm:,}", f"{n_norm / total:.1%} of records", delta_color="off")
    c3.metric("Malicious Traffic", f"{n_mal:,}", f"{n_mal / total:.1%} of records", delta_color="off")

    st.bar_chart(pd.DataFrame({"Records": [n_norm, n_mal]}, index=["Normal", "Malicious"]))

    loaded = load_model()
    metrics = loaded.get("metrics") if "error" not in loaded else None
    if metrics:
        st.subheader("Model Evaluation Metrics")
        st.caption("Measured on a held-out 20% test split during training.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        m2.metric("Precision", f"{metrics['precision']:.2%}")
        m3.metric("Recall", f"{metrics['recall']:.2%}")
        m4.metric("F1-Score", f"{metrics['f1_score']:.2%}")

    ev = st.session_state.evaluation
    if ev:
        st.subheader("Accuracy on the Uploaded File")
        st.caption("Your file contained a 'label' column, so the predictions were checked against it.")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Accuracy", f"{ev['accuracy']:.2%}")
        e2.metric("Precision", f"{ev['precision']:.2%}")
        e3.metric("Recall", f"{ev['recall']:.2%}")
        e4.metric("F1-Score", f"{ev['f1_score']:.2%}")
        cm = pd.DataFrame(
            [[ev["tn"], ev["fp"]], [ev["fn"], ev["tp"]]],
            index=["Actually Normal", "Actually Attack"],
            columns=["Predicted Normal", "Predicted Attack"],
        )
        st.write("Confusion matrix")
        st.dataframe(cm)

    st.subheader("Detected Malicious Records")
    flagged = res[res["prediction"] == "Malicious"].sort_values("attack_probability", ascending=False)
    if flagged.empty:
        st.success("No malicious records were detected.")
    else:
        st.caption("Most suspicious first (showing up to 200 rows).")
        st.dataframe(flagged.head(200))

    st.download_button(
        "⬇️ Download full results (CSV)",
        data=res.to_csv(index=False).encode("utf-8"),
        file_name="cyberguard_results.csv",
        mime="text/csv",
    )


page = st.session_state.page
if page == "🏠 Home":
    home_page()
elif page == "📤 Upload Data":
    upload_page()
elif page == "📡 Network Traffic Analysis":
    analysis_page()
elif page == "📊 Results":
    results_page()

st.markdown("---")
st.caption("AI-Based Cyberattack Detection System Using Machine Learning • B.Tech CSE Project")

import streamlit as st
import pandas as pd

st.set_page_config(page_title="AI Cyberattack Detection System", page_icon="🛡️", layout="wide")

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

if "df" not in st.session_state:
    st.session_state.df = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "page" not in st.session_state:
    st.session_state.page = "🏠 Home"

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
        "**Random Forest** machine learning model. Upload a CSV file of "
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
    st.write("Upload a CSV file containing network traffic records.")
    uploaded = st.file_uploader("Choose a CSV file", type=["csv"])

    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            if df.empty:
                st.error("The file has no data rows. Please upload another file.")
                return
            st.session_state.df = df
            st.session_state.filename = uploaded.name
            st.success(f"✅ '{uploaded.name}' uploaded successfully.")
        except pd.errors.EmptyDataError:
            st.error("❌ The file is empty. Please upload a valid CSV.")
            return
        except Exception as e:
            st.error(f"❌ Could not read this file as CSV: {e}")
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
        st.warning("⚠️ No data yet. Please upload a CSV file first.")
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
        info = pd.DataFrame({
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Missing": df.isna().sum().values,
        })
        st.dataframe(info)
    with tab3:
        numeric = df.select_dtypes(include="number")
        if numeric.empty:
            st.info("No numeric columns to summarize.")
        else:
            st.dataframe(numeric.describe())

    st.markdown("---")
    if st.button("🔍 Analyze Traffic", type="primary"):
        st.info(
            "The prediction model is not connected yet. "
            "In Phase 2 this button will call Diwanshi's Random Forest function."
        )


def results_page():
    st.title("📊 Results")
    if st.session_state.df is None:
        st.warning("⚠️ Upload a CSV file and run the analysis first.")
        return
    st.info("No analysis has been run yet. Results will appear here in Phase 2.")
    st.subheader("Traffic Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Records Analyzed", "—")
    c2.metric("Normal Traffic", "—")
    c3.metric("Malicious Traffic", "—")
    st.subheader("Model Evaluation Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", "—")
    m2.metric("Precision", "—")
    m3.metric("Recall", "—")
    m4.metric("F1-Score", "—")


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

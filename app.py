import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from ucimlrepo import fetch_ucirepo


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Maintenance Intelligence",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROFESSIONAL DARK UI
# ============================================================

st.markdown("""
<style>

/* ================= GLOBAL THEME ================= */

:root {
    --background-color: #080E18;
    --secondary-background-color: #0C1522;
    --text-color: #F1F5F9;
    --primary-color: #14B8A6;
}

.stApp {
    background: #080E18 !important;
    color: #F1F5F9 !important;
}

html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background-color: #080E18 !important;
}

/* MAIN CONTENT */

.block-container {
    max-width: 1450px !important;
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
}

/* ================= SIDEBAR ================= */

[data-testid="stSidebar"] {
    background-color: #0C1522 !important;
}

[data-testid="stSidebar"] > div {
    background-color: #0C1522 !important;
}

[data-testid="stSidebar"] * {
    color: #DCE6F2 !important;
}

/* Sidebar navigation */

[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 8px !important;
}

[data-testid="stSidebar"] [role="radio"] {
    background: transparent !important;
    border-radius: 8px !important;
    padding: 10px !important;
}

[data-testid="stSidebar"] [role="radio"]:hover {
    background: #17263A !important;
}

//* ================= TYPOGRAPHY ================= */

/* Import modern font */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* Global font */
html,
body,
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stSidebar"],
[data-testid="stMarkdownContainer"],
input,
button,
textarea,
select {
    font-family: 'Inter', sans-serif !important;
}

/* Main page title */
h1 {
    font-size: 32px !important;
    font-weight: 800 !important;
    letter-spacing: -0.8px !important;
    color: #F8FAFC !important;
}

/* Section headings */
h2 {
    font-size: 24px !important;
    font-weight: 700 !important;
    letter-spacing: -0.4px !important;
    color: #F8FAFC !important;
}

/* Smaller headings */
h3 {
    font-size: 19px !important;
    font-weight: 650 !important;
    color: #E2E8F0 !important;
}

h4, h5, h6 {
    font-weight: 600 !important;
    color: #E2E8F0 !important;
}

/* Body text */
p, li, label {
    font-size: 15px !important;
    line-height: 1.65 !important;
    color: #C7D4E3 !important;
}

/* Metric numbers */
[data-testid="stMetricValue"] {
    font-size: 28px !important;
    font-weight: 750 !important;
    letter-spacing: -0.5px !important;
}

/* Metric labels */
[data-testid="stMetricLabel"] {
    font-size: 13px !important;
    font-weight: 500 !important;
    letter-spacing: 0.3px !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    font-family: 'Inter', sans-serif !important;
}

[data-testid="stSidebar"] p {
    font-size: 13px !important;
}

/* Buttons */
button {
    font-family: 'Inter', sans-serif !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

/* Input text */
input,
textarea {
    font-size: 14px !important;
}

/* Hero title */
.hero h1 {
    font-size: 32px !important;
    font-weight: 800 !important;
    letter-spacing: -1px !important;
}

/* Hero subtitle */
.hero p {
    font-size: 15px !important;
    font-weight: 400 !important;
}

/* ================= METRIC CARDS ================= */

[data-testid="stMetric"] {
    background: #111D2D !important;
    border: 1px solid #26384D !important;
    border-radius: 14px !important;
    padding: 18px 20px !important;
}

[data-testid="stMetricLabel"] {
    color: #94A3B8 !important;
}

[data-testid="stMetricValue"] {
    color: #F8FAFC !important;
    font-weight: 700 !important;
}

/* ================= BUTTONS ================= */

.stButton button,
.stFormSubmitButton button,
.stDownloadButton button {
    background-color: #0F766E !important;
    color: #FFFFFF !important;
    border: 1px solid #14B8A6 !important;
    border-radius: 9px !important;
    min-height: 42px !important;
    font-weight: 600 !important;
}

.stButton button:hover,
.stFormSubmitButton button:hover,
.stDownloadButton button:hover {
    background-color: #14B8A6 !important;
    color: #FFFFFF !important;
}

/* ================= INPUTS ================= */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #111D2D !important;
    color: #F1F5F9 !important;
    border: 1px solid #26384D !important;
    border-radius: 8px !important;
}

/* ================= DROPDOWNS ================= */

[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
    background: #111D2D !important;
    border-color: #26384D !important;
}

/* ================= FORMS ================= */

[data-testid="stForm"] {
    background: #0E1928 !important;
    border: 1px solid #26384D !important;
    border-radius: 15px !important;
    padding: 22px !important;
}

/* ================= EXPANDERS ================= */

[data-testid="stExpander"] {
    background: #0E1928 !important;
    border: 1px solid #26384D !important;
    border-radius: 12px !important;
}

/* ================= TABLES ================= */

[data-testid="stDataFrame"] {
    background: #111D2D !important;
    border: 1px solid #26384D !important;
    border-radius: 10px !important;
}

/* ================= HERO ================= */

.hero {
    background: linear-gradient(
        120deg,
        #102238,
        #10343A
    ) !important;

    border: 1px solid #1E4555 !important;
    border-radius: 17px !important;
    padding: 25px 28px !important;
    margin-bottom: 24px !important;
}

.hero h1 {
    color: #F8FAFC !important;
    font-size: 30px !important;
    font-weight: 750 !important;
}

.hero p {
    color: #A8BDCF !important;
}

/* ================= CUSTOM CARDS ================= */

.section-card {
    background: #111D2D !important;
    border: 1px solid #26384D !important;
    border-radius: 14px !important;
    padding: 20px !important;
    margin-bottom: 14px !important;
}

/* ================= DIVIDERS ================= */

hr {
    border-color: #26384D !important;
}

/* ================= HEADER ================= */

header[data-testid="stHeader"] {
    background: #080E18 !important;
}

/* ================= FOOTER ================= */

footer {
    visibility: hidden !important;
}

/* ================= SCROLLBAR ================= */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #080E18;
}

::-webkit-scrollbar-thumb {
    background: #26384D;
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: #14B8A6;
}

</style>
""", unsafe_allow_html=True)
# ============================================================
# CONSTANTS
# ============================================================

FEATURES = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear"
]

NUMERIC_FEATURES = FEATURES[1:]


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_data():

    dataset = fetch_ucirepo(id=601)

    X = dataset.data.features.copy()
    y = dataset.data.targets.copy()

    data = X.copy()

    data["Machine failure"] = y.iloc[:, 0].values

    return data


# ============================================================
# MODEL TRAINING
# ============================================================

@st.cache_resource
def train_model():

    data = load_data()

    X = data[FEATURES]
    y = data["Machine failure"]

    preprocess = ColumnTransformer(
        [
            (
                "type",
                OneHotEncoder(handle_unknown="ignore"),
                ["Type"]
            )
        ],
        remainder="passthrough"
    )

    pipeline = Pipeline(
        [
            (
                "preprocessor",
                preprocess
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    scores = {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0
        ),
        "F1 Score": f1_score(
            y_test,
            predictions,
            zero_division=0
        )
    }

    return pipeline, data, scores


# ============================================================
# LOAD SYSTEM
# ============================================================

with st.spinner("Initializing Maintenance Intelligence..."):

    try:
        model, df, scores = train_model()

    except Exception as err:

        st.error(
            f"Unable to initialize the model or dataset: {err}"
        )

        st.stop()


total_records = len(df)

failure_count = int(
    df["Machine failure"].sum()
)

normal_count = total_records - failure_count

failure_rate = (
    failure_count / total_records
) * 100


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("# ⚙️ Maintenance")
    st.caption("INTELLIGENCE PLATFORM")

    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Machine Monitoring",
            "Predict Failure",
            "Analytics & Reports",
            "Model Information"
        ],
        label_visibility="visible"
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")

    st.success("AI Model Online")

    st.caption("Dataset: AI4I 2020")
    st.caption("Algorithm: Random Forest")
    st.caption("Status: Ready")

    st.divider()

    st.caption(
        "Maintenance Intelligence Platform"
    )

    st.caption(
        "Academic Predictive Maintenance Project"
    )


# ============================================================
# HEADER
# ============================================================

st.markdown("""
<div class="hero">
    <h1>⚙️ Maintenance Intelligence</h1>
    <p>
        Industrial machine monitoring, predictive analytics
        and maintenance decision support.
    </p>
</div>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def page_header(title, description):

    st.markdown(f"## {title}")

    st.markdown(
        f"<p class='small-note'>{description}</p>",
        unsafe_allow_html=True
    )

    st.divider()


def show_kpis():

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dataset Records",
        f"{total_records:,}"
    )

    col2.metric(
        "Recorded Failures",
        f"{failure_count:,}"
    )

    col3.metric(
        "Normal Records",
        f"{normal_count:,}"
    )

    col4.metric(
        "Historical Failure Rate",
        f"{failure_rate:.2f}%"
    )


def prepare_machine_table(data):

    display = data.copy()

    display["Status"] = np.where(
        display["Machine failure"] == 1,
        "Failure recorded",
        "Normal"
    )

    display = display.rename(
        columns={
            "Type": "Machine Type",
            "Air temperature": "Air Temp (K)",
            "Process temperature": "Process Temp (K)",
            "Rotational speed": "Speed (rpm)",
            "Torque": "Torque (Nm)",
            "Tool wear": "Tool Wear (min)"
        }
    )

    return display


def show_latest_result():

    if "latest_result" not in st.session_state:

        st.info(
            "Run an assessment to view the prediction here."
        )

        return

    result = st.session_state.latest_result

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Failure Probability",
        f"{result['risk_pct']:.2f}%"
    )

    col2.metric(
        "Risk Classification",
        result["level"]
    )

    col3.metric(
        "Model Output",
        "FAILURE" if result["prediction"] else "NORMAL"
    )

    st.markdown(
        f"""
        <div style="
            background:{result['color']}15;
            border:1px solid {result['color']};
            border-radius:13px;
            padding:18px;
            margin:12px 0;
        ">
            <div style="
                color:{result['color']};
                font-size:22px;
                font-weight:750;
            ">
                {result['level']} RISK
            </div>

            <div style="
                color:#e6edf6;
                margin-top:8px;
            ">
                {result['recommendation']}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.expander("View sensor readings"):

        st.dataframe(
            result["input"],
            use_container_width=True,
            hide_index=True
        )

    report = result["input"].copy()

    report["Model Output"] = (
        "FAILURE" if result["prediction"] else "NORMAL"
    )

    report["Failure Probability (%)"] = round(
        result["risk_pct"],
        2
    )

    report["Risk Level"] = result["level"]

    report["Recommendation"] = result["recommendation"]

    st.download_button(
        "Download Assessment CSV",
        data=report.to_csv(index=False),
        file_name="machine_health_assessment.csv",
        mime="text/csv"
    )


def show_history():

    if st.session_state.prediction_history:

        history = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction History",
            data=history.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No assessments have been performed in this session."
        )


# ============================================================
# PAGE 1 — OVERVIEW
# ============================================================

if selected_page == "Overview":

    page_header(
        "System Overview",
        "Summary of machine data, historical failures and system performance."
    )

    show_kpis()

    st.markdown("## Historical Machine Reliability")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Machine Status Distribution")

        status_data = pd.DataFrame(
            {
                "Status": ["Normal", "Failure"],
                "Records": [normal_count, failure_count]
            }
        )

        st.bar_chart(
            status_data.set_index("Status"),
            use_container_width=True
        )

    with col2:

        st.markdown("### Failure Rate by Machine Type")

        type_summary = (
            df.groupby("Type")["Machine failure"]
            .agg(["count", "sum"])
        )

        type_summary["Failure Rate (%)"] = (
            type_summary["sum"]
            / type_summary["count"]
            * 100
        )

        type_summary = type_summary.rename(
            columns={
                "count": "Total Machines",
                "sum": "Failures"
            }
        )

        st.bar_chart(
            type_summary[["Failure Rate (%)"]],
            use_container_width=True
        )

    st.markdown("## Model Performance")

    metric_cols = st.columns(4)

    for col, (name, value) in zip(
        metric_cols,
        scores.items()
    ):

        col.metric(
            name,
            f"{value * 100:.2f}%"
        )

    st.markdown("## Recent Machine Assessments")

    if st.session_state.prediction_history:

        history = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history.head(5),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No predictions yet. Go to Predict Failure to assess a machine."
        )

    st.caption(
        "Historical dataset analysis. This application is not connected to live factory equipment."
    )


# ============================================================
# PAGE 2 — MACHINE MONITORING
# ============================================================

elif selected_page == "Machine Monitoring":

    page_header(
        "Machine Monitoring",
        "Explore historical machine readings and failure records."
    )

    display_df = prepare_machine_table(df)

    col1, col2, col3 = st.columns(3)

    with col1:

        machine_filter = st.selectbox(
            "Machine Type",
            ["All", "L", "M", "H"]
        )

    with col2:

        status_filter = st.selectbox(
            "Machine Status",
            [
                "All",
                "Normal",
                "Failure recorded"
            ]
        )

    with col3:

        search_text = st.text_input(
            "Search",
            placeholder="Search machine type..."
        )

    filtered_df = display_df.copy()

    if machine_filter != "All":

        filtered_df = filtered_df[
            filtered_df["Machine Type"] == machine_filter
        ]

    if status_filter == "Normal":

        filtered_df = filtered_df[
            filtered_df["Status"] == "Normal"
        ]

    elif status_filter == "Failure recorded":

        filtered_df = filtered_df[
            filtered_df["Status"] == "Failure recorded"
        ]

    if search_text:

        filtered_df = filtered_df[
            filtered_df["Machine Type"]
            .astype(str)
            .str.contains(
                search_text,
                case=False,
                na=False
            )
        ]

    filtered_total = len(filtered_df)

    filtered_failures = int(
        (filtered_df["Status"] == "Failure recorded").sum()
    )

    filtered_normal = filtered_total - filtered_failures

    filtered_rate = (
        filtered_failures / filtered_total * 100
        if filtered_total > 0
        else 0
    )

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Filtered Records",
        f"{filtered_total:,}"
    )

    k2.metric(
        "Normal",
        f"{filtered_normal:,}"
    )

    k3.metric(
        "Failures",
        f"{filtered_failures:,}"
    )

    k4.metric(
        "Failure Rate",
        f"{filtered_rate:.2f}%"
    )

    st.markdown("## Machine Records")

    cols = [
        "Machine Type",
        "Air Temp (K)",
        "Process Temp (K)",
        "Speed (rpm)",
        "Torque (Nm)",
        "Tool Wear (min)",
        "Status"
    ]

    st.dataframe(
        filtered_df[cols].head(200),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        f"Showing up to 200 of {filtered_total:,} matching records."
    )

    st.download_button(
        "Download Filtered Machine Data",
        data=filtered_df.to_csv(index=False),
        file_name="filtered_machine_data.csv",
        mime="text/csv"
    )


# ============================================================
# PAGE 3 — PREDICT FAILURE
# ============================================================

elif selected_page == "Predict Failure":

    page_header(
        "Predict Machine Failure",
        "Enter sensor measurements to estimate machine failure probability."
    )

    st.markdown("## Machine Operating Parameters")

    with st.form(
        "machine_assessment",
        clear_on_submit=False
    ):

        left, right = st.columns(2)

        with left:

            machine_type = st.selectbox(
                "Machine Type",
                ["L", "M", "H"],
                help="L = Low, M = Medium, H = High"
            )

            air_temp = st.number_input(
                "Air Temperature (K)",
                min_value=290.0,
                max_value=310.0,
                value=300.0,
                step=0.1
            )

            process_temp = st.number_input(
                "Process Temperature (K)",
                min_value=300.0,
                max_value=320.0,
                value=310.0,
                step=0.1
            )

        with right:

            rotational_speed = st.number_input(
                "Rotational Speed (rpm)",
                min_value=1000,
                max_value=3000,
                value=1500,
                step=10
            )

            torque = st.number_input(
                "Torque (Nm)",
                min_value=3.0,
                max_value=80.0,
                value=20.0,
                step=0.1
            )

            tool_wear = st.number_input(
                "Tool Wear (minutes)",
                min_value=0,
                max_value=300,
                value=10,
                step=1
            )

        predict_clicked = st.form_submit_button(
            "⚡ Run Machine Health Assessment",
            use_container_width=True
        )

    # PROCESS PREDICTION

    if predict_clicked:

        input_data = pd.DataFrame(
            [
                [
                    machine_type,
                    air_temp,
                    process_temp,
                    rotational_speed,
                    torque,
                    tool_wear
                ]
            ],
            columns=FEATURES
        )

        prediction = int(
            model.predict(input_data)[0]
        )

        probability = model.predict_proba(
            input_data
        )[0]

        failure_idx = list(
            model.classes_
        ).index(1)

        risk_pct = float(
            probability[failure_idx] * 100
        )

        # Illustrative project risk categories

        if risk_pct < 10:

            level = "LOW"

            color = "#35c995"

            recommendation = (
                "Continue normal operation and routine monitoring. "
                "Follow the planned maintenance schedule."
            )

        elif risk_pct < 30:

            level = "MODERATE"

            color = "#f0c64a"

            recommendation = (
                "Monitor the readings closely. Review sensor values "
                "and inspect during the next planned maintenance."
            )

        elif risk_pct < 60:

            level = "HIGH"

            color = "#f59e0b"

            recommendation = (
                "Consider scheduling a preventive inspection. "
                "Review torque, temperatures and tool wear."
            )

        else:

            level = "CRITICAL"

            color = "#f16b72"

            recommendation = (
                "Arrange a prompt inspection and verify machine "
                "condition with qualified maintenance personnel."
            )

        st.session_state.latest_result = {
            "input": input_data,
            "prediction": prediction,
            "risk_pct": risk_pct,
            "level": level,
            "color": color,
            "recommendation": recommendation
        }

        record = {
            "Machine Type": machine_type,
            "Air Temperature (K)": air_temp,
            "Process Temperature (K)": process_temp,
            "Rotational Speed (rpm)": rotational_speed,
            "Torque (Nm)": torque,
            "Tool Wear (min)": tool_wear,
            "Failure Probability (%)": round(risk_pct, 2),
            "Risk": level,
            "Model Output": (
                "FAILURE" if prediction else "NORMAL"
            )
        }

        st.session_state.prediction_history.insert(
            0,
            record
        )

        st.session_state.prediction_history = (
            st.session_state.prediction_history[:25]
        )

    # DISPLAY RESULT

    st.markdown("---")

    st.markdown("## Assessment Result")

    show_latest_result()

    st.warning(
        "Risk categories are illustrative project thresholds, "
        "not validated industrial safety limits. Model probability "
        "does not guarantee that a machine will or will not fail."
    )


# ============================================================
# PAGE 4 — ANALYTICS & REPORTS
# ============================================================

elif selected_page == "Analytics & Reports":

    page_header(
        "Analytics & Reports",
        "Historical failure analysis and prediction reporting."
    )

    st.markdown("## Historical Dataset Analytics")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### Failures by Machine Type")

        failure_by_type = (
            df.groupby("Type")["Machine failure"]
            .sum()
            .rename("Failures")
        )

        st.bar_chart(
            failure_by_type,
            use_container_width=True
        )

    with col2:

        st.markdown("### Failure Rate by Tool Wear")

        wear_df = df.copy()

        wear_df["Tool Wear Group"] = pd.cut(
            wear_df["Tool wear"],
            bins=[-1, 50, 100, 150, 200, 250, 300],
            labels=[
                "0-50",
                "51-100",
                "101-150",
                "151-200",
                "201-250",
                "251-300"
            ]
        )

        wear_summary = (
            wear_df.groupby(
                "Tool Wear Group",
                observed=False
            )["Machine failure"]
            .mean()
            * 100
        )

        wear_summary = wear_summary.rename(
            "Failure Rate (%)"
        )

        st.bar_chart(
            wear_summary,
            use_container_width=True
        )

    st.markdown("## Historical Failure Rate by Machine Type")

    type_analysis = (
        df.groupby("Type")["Machine failure"]
        .agg(
            Total_Records="count",
            Failures="sum"
        )
    )

    type_analysis["Normal Records"] = (
        type_analysis["Total_Records"]
        - type_analysis["Failures"]
    )

    type_analysis["Failure Rate (%)"] = (
        type_analysis["Failures"]
        / type_analysis["Total_Records"]
        * 100
    )

    type_analysis = type_analysis.rename(
        columns={
            "Total_Records": "Total Records"
        }
    )

    st.dataframe(
        type_analysis.round(2),
        use_container_width=True
    )

    st.download_button(
        "Download Historical Analytics",
        data=type_analysis.to_csv(),
        file_name="historical_failure_analytics.csv",
        mime="text/csv"
    )

    st.markdown("## Prediction History")

    show_history()

    if st.session_state.prediction_history:

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()


# ============================================================
# PAGE 5 — MODEL INFORMATION
# ============================================================

elif selected_page == "Model Information":

    page_header(
        "Model Information",
        "Machine learning model performance, training configuration and dataset."
    )

    st.markdown("## Evaluation Performance")

    metric_cols = st.columns(4)

    for col, (name, value) in zip(
        metric_cols,
        scores.items()
    ):

        col.metric(
            name,
            f"{value * 100:.2f}%"
        )

    st.markdown("## Model Configuration")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        ### Algorithm

        - Random Forest Classifier
        - 150 decision trees
        - Balanced class weights
        - Random state: 42
        - Scikit-learn pipeline
        """)

    with col2:

        st.markdown("""
        ### Training Process

        - 80% training data
        - 20% testing data
        - Stratified train-test split
        - One-hot encoding for machine type
        - Numeric features passed through
        """)

    st.markdown("## Feature Importance")

    try:

        preprocessor = model.named_steps[
            "preprocessor"
        ]

        classifier = model.named_steps[
            "classifier"
        ]

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        importances = classifier.feature_importances_

        importance_df = pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance": importances
            }
        )

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        st.bar_chart(
            importance_df.set_index("Feature"),
            use_container_width=True
        )

        st.dataframe(
            importance_df,
            use_container_width=True,
            hide_index=True
        )

    except Exception as err:

        st.warning(
            f"Feature importance could not be displayed: {err}"
        )

    st.markdown("## Dataset Information")

    d1, d2, d3 = st.columns(3)

    d1.metric(
        "Dataset",
        "AI4I 2020"
    )

    d2.metric(
        "Source",
        "UCI Repository"
    )

    d3.metric(
        "Total Records",
        f"{total_records:,}"
    )

    st.markdown("""
    ### Input Features

    | Feature | Description |
    |---|---|
    | Type | Machine quality type (L, M, H) |
    | Air temperature | Ambient air temperature in Kelvin |
    | Process temperature | Operating process temperature in Kelvin |
    | Rotational speed | Machine rotation speed in rpm |
    | Torque | Rotational torque in Nm |
    | Tool wear | Tool wear in minutes |

    ### Target

    **Machine failure:** Binary classification.

    - `0` = Normal operation
    - `1` = Machine failure
    """)

    st.warning(
        "This is an academic machine-learning prototype using "
        "historical dataset records. It is not connected to live "
        "industrial machinery. The predictions and risk bands "
        "should not be used as a substitute for professional "
        "maintenance decisions."
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("""
<div style="
    margin-top:35px;
    padding-top:16px;
    border-top:1px solid #263a53;
    color:#7f96ae;
    font-size:12px;
">
    Maintenance Intelligence Platform
    · AI4I 2020 Dataset
    · Random Forest
    · Academic Prototype
</div>
""", unsafe_allow_html=True)
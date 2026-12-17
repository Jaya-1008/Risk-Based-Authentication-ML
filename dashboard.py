
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"

st.set_page_config(
    page_title="RBA Analysis Dashboard",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Risk-Based Authentication Analysis")
st.caption(
    "Foundations of Data Science | Existing results only — no model retraining"
)

st.info(
    "This dashboard reads saved CSVs, JSON summaries and figures. "
    "It does not modify your existing results."
)


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def csv(name):
    path = TABLES / name

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except Exception as e:
        st.warning(f"Could not read {name}: {e}")
        return pd.DataFrame()


def json_file(name):
    path = TABLES / name

    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    return {}


def col(df, *names):
    if df.empty:
        return None

    mapping = {
        str(c).strip().lower(): c
        for c in df.columns
    }

    for name in names:
        if name.lower() in mapping:
            return mapping[name.lower()]

    for column in df.columns:
        if any(name.lower() in str(column).lower() for name in names):
            return column

    return None


def table(df, height=360):
    if df.empty:
        st.warning("File is missing or empty.")
    else:
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            height=height
        )


def filter_chi_square(df):
    """
    Keep only Chi-square test result rows.

    Searches the available text columns for common
    Chi-square test names.
    """

    if df.empty:
        return pd.DataFrame()

    # First check whether the file itself is specifically
    # a Chi-square results file.
    text = " ".join(str(c).lower() for c in df.columns)

    if "chi_square" in text or "chi-square" in text:
        return df

    # Find a column that identifies the test type.
    test_column = col(
        df,
        "Test",
        "Test Name",
        "Test Type",
        "Statistical Test",
        "Method"
    )

    if test_column:
        values = df[test_column].astype(str)

        mask = values.str.contains(
            r"chi[\s_-]*square|chi2",
            case=False,
            regex=True,
            na=False
        )

        if mask.any():
            return df.loc[mask].reset_index(drop=True)

    # Fallback: search all text columns for Chi-square labels.
    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    if len(text_columns) > 0:
        mask = pd.Series(False, index=df.index)

        for column in text_columns:
            mask |= df[column].astype(str).str.contains(
                r"chi[\s_-]*square|chi2",
                case=False,
                regex=True,
                na=False
            )

        return df.loc[mask].reset_index(drop=True)

    return pd.DataFrame()


# ---------------------------------------------------------
# LOAD EXISTING RESULT FILES
# ---------------------------------------------------------

comp = csv("model_comparison_results.csv")
brier = csv("brier_score_results.csv")
pareto = csv("pareto_analysis.csv")
sampling_validation = csv("sampling_validation_report.csv")

# Statistical results file used for Chi-square filtering.
stats = csv("statistical_test_results.csv")

# If a separate Chi-square file exists, use it.
separate_chi = csv("chi_square_test_results.csv")

if not separate_chi.empty:
    chi_square = separate_chi
else:
    chi_square = filter_chi_square(stats)


# ---------------------------------------------------------
# IDENTIFY MODEL COMPARISON COLUMNS
# ---------------------------------------------------------

method = col(comp, "Sampling Method")
model = col(comp, "Model")

ap = col(
    comp,
    "Average Precision (PR-AUC)",
    "Average Precision",
    "PR-AUC"
)

precision = col(comp, "Precision")
recall = col(comp, "Recall")
f1 = col(comp, "F1 Score", "F1")
rank = col(comp, "Overall Rank", "Rank")

tn = col(comp, "True Negatives")
fp = col(comp, "False Positives")
fn = col(comp, "False Negatives")
tp = col(comp, "True Positives")


# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

page = st.sidebar.radio(
    "Navigate",
    [
        "Overview",
        "Dataset & EDA",
        "Sampling Methods",
        "Model Comparison",
        "Takeover Detection",
        "Pareto Optimization",
        "Chi-square Test Results"
    ]
)

st.sidebar.caption(
    "Choose a section to explore the saved project results."
)


# =========================================================
# 1. OVERVIEW
# =========================================================

if page == "Overview":

    st.header("Project overview")

    st.write(
        "This project investigates login behavior and compares "
        "risk-based authentication models for detecting "
        "account-takeover attempts."
    )

    if not comp.empty and ap:

        best = comp.loc[
            pd.to_numeric(
                comp[ap],
                errors="coerce"
            ).idxmax()
        ]

        a, b, c, d = st.columns(4)

        a.metric(
            "Model combinations",
            len(comp)
        )

        b.metric(
            "Best Average Precision",
            f"{float(best[ap]):.4f}"
        )

        c.metric(
            "AP-leading model",
            str(best[model]) if model else "See table"
        )

        d.metric(
            "Sampling method",
            str(best[method]) if method else "See table"
        )

    st.markdown(
        "**Workflow:** Dataset audit → preprocessing → sampling → "
        "model training → evaluation → feature analysis → "
        "statistical testing → Pareto optimization → validation."
    )

    st.markdown("### How to interpret this project")

    st.write(
        "Because takeover attempts are rare, accuracy alone is not enough. "
        "Compare Average Precision, recall, precision, false positives, "
        "calibration where available, and uncertainty."
    )

    if not comp.empty:
        table(
            comp.sort_values(rank) if rank else comp,
            500
        )
    else:
        st.warning("Model comparison results are unavailable.")


# =========================================================
# 2. DATASET & EDA
# =========================================================

elif page == "Dataset & EDA":

    st.header("Dataset profile and exploratory data analysis")

    files = [
        ("descriptive_dataset_summary.csv", "Dataset summary"),
        ("dataset_target_distribution.csv", "Dataset target distribution"),
        ("target_distribution.csv", "Target distribution"),
        ("dataset_missing_values.csv", "Missing values"),
        ("descriptive_missing_values.csv", "Detailed missing values"),
        ("column_data_types.csv", "Column data types"),
        ("eda_correlation_matrix.csv", "Correlation matrix"),
        ("eda_device_type.csv", "Device type"),
        ("eda_day_of_week.csv", "Login activity by weekday"),
        ("eda_login_hour.csv", "Login activity by hour"),
        ("eda_attack_ip.csv", "Attack IP summary"),
        ("eda_rtt_missingness.csv", "RTT missingness"),
        ("feature_audit_missing.csv", "Feature missingness audit"),
        ("feature_audit_country.csv", "Country feature audit"),
    ]

    for filename, title in files:

        df = csv(filename)

        if not df.empty:

            with st.expander(
                title,
                expanded=title in (
                    "Dataset summary",
                    "Dataset target distribution"
                )
            ):

                table(df)

                nums = df.select_dtypes(
                    include="number"
                ).columns.tolist()

                cats = [
                    c for c in df.columns
                    if c not in nums
                ]

                if (
                    nums
                    and cats
                    and df[cats[0]].nunique() <= 50
                ):

                    st.plotly_chart(
                        px.bar(
                            df,
                            x=cats[0],
                            y=nums[0],
                            title=title
                        ),
                        use_container_width=True
                    )

    st.subheader("Saved EDA figures")

    figures_dir = ROOT / "results" / "figures"

    imgs = (
        list(figures_dir.glob("*.png"))
        if figures_dir.exists()
        else []
    )

    imgs = [
        p for p in imgs
        if any(
            x in p.name.lower()
            for x in [
                "target",
                "missing",
                "device",
                "browser",
                "os_",
                "login_activity",
                "takeover",
                "correlation",
                "rtt"
            ]
        )
    ]

    for i in range(0, len(imgs), 2):

        columns = st.columns(2)

        for j, pane in enumerate(columns):

            if i + j < len(imgs):

                pane.image(
                    str(imgs[i + j]),
                    caption=imgs[i + j].name,
                    use_container_width=True
                )


# =========================================================
# 3. SAMPLING METHODS
# =========================================================

elif page == "Sampling Methods":

    st.header("Sampling-method comparison")

    if comp.empty or not method:

        st.error("Model comparison table unavailable.")

    else:

        metric_options = [
            x for x in [
                ap,
                precision,
                recall,
                f1
            ]
            if x
        ]

        chosen = st.selectbox(
            "Metric",
            metric_options
        )

        st.plotly_chart(
            px.bar(
                comp,
                x=method,
                y=chosen,
                color=model,
                barmode="group",
                title=f"{chosen} by sampling method"
            ),
            use_container_width=True
        )

        st.subheader("Sampling validation")

        table(sampling_validation)

        for filename in [
            "current_user_history_summary.csv",
            "training_dataset_summary.csv"
        ]:

            df = csv(filename)

            if not df.empty:

                with st.expander(
                    filename.replace("_", " ").title()
                ):
                    table(df)

        for filename in [
            "random_undersampling_summary.json",
            "stratified_random_sampling_summary.json",
            "user_level_sampling_summary.json"
        ]:

            obj = json_file(filename)

            if obj:

                with st.expander(
                    filename.replace("_", " ").title()
                ):
                    st.json(obj)


# =========================================================
# 4. MODEL COMPARISON
# =========================================================

elif page == "Model Comparison":

    st.header("Compare all saved model combinations")

    if comp.empty:

        st.error("model_comparison_results.csv not found.")

    else:

        chosen_method = st.selectbox(
            "Sampling method",
            ["All"] + sorted(
                comp[method].dropna().astype(str).unique().tolist()
            )
        )

        data = comp.copy()

        if chosen_method != "All":

            data = data[
                data[method].astype(str) == chosen_method
            ]

        metrics = [
            x for x in [
                ap,
                precision,
                recall,
                f1
            ]
            if x
        ]

        chosen_metric = st.selectbox(
            "Performance metric",
            metrics
        )

        st.plotly_chart(
            px.bar(
                data.sort_values(
                    chosen_metric,
                    ascending=False
                ),
                x=model,
                y=chosen_metric,
                color=method,
                hover_data=[
                    x for x in [
                        rank,
                        fp,
                        fn,
                        tp
                    ]
                    if x
                ],
                title=f"{chosen_metric} comparison"
            ),
            use_container_width=True
        )

        table(
            data.sort_values(rank) if rank else data,
            520
        )

        st.subheader("Brier score")

        st.caption(
            "Lower Brier score indicates lower squared error "
            "in predicted probabilities; only calculated values are shown."
        )

        if not brier.empty:

            brier_score_column = col(
                brier,
                "Brier Score"
            )

            if brier_score_column:

                table(
                    brier.sort_values(
                        brier_score_column
                    )
                )

                brier_model = col(brier, "Model")
                brier_method = col(brier, "Sampling Method")

                if brier_model and brier_method:

                    st.plotly_chart(
                        px.bar(
                            brier,
                            x=brier_model,
                            y=brier_score_column,
                            color=brier_method,
                            barmode="group",
                            title="Brier score by model and sampling method"
                        ),
                        use_container_width=True
                    )

        else:

            st.warning("Brier score results file is unavailable.")


# =========================================================
# 5. TAKEOVER DETECTION
# =========================================================

elif page == "Takeover Detection":

    st.header("Takeover detection and false alarms")

    if comp.empty or not all([tn, fp, fn, tp]):

        st.warning(
            "Confusion-matrix counts are unavailable."
        )

    else:

        labels = (
            comp[method].astype(str)
            + " · "
            + comp[model].astype(str)
        )

        selected = st.selectbox(
            "Choose model",
            labels.tolist()
        )

        r = comp.iloc[
            labels.tolist().index(selected)
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Takeovers detected (TP)",
            int(r[tp])
        )

        c2.metric(
            "Takeovers missed (FN)",
            int(r[fn])
        )

        c3.metric(
            "False alarms (FP)",
            int(r[fp])
        )

        c4.metric(
            "Normal logins cleared (TN)",
            int(r[tn])
        )

        matrix = pd.DataFrame(
            [
                [int(r[tn]), int(r[fp])],
                [int(r[fn]), int(r[tp])]
            ],
            index=[
                "Actual normal",
                "Actual takeover"
            ],
            columns=[
                "Predicted normal",
                "Predicted takeover"
            ]
        )

        st.plotly_chart(
            px.imshow(
                matrix,
                text_auto=True,
                aspect="auto",
                color_continuous_scale="Blues",
                title=f"Confusion matrix — {selected}"
            ),
            use_container_width=True
        )

        if recall and precision:

            x, y = st.columns(2)

            x.metric(
                "Recall",
                f"{float(r[recall]):.2%}"
            )

            y.metric(
                "Precision",
                f"{float(r[precision]):.2%}"
            )

        st.caption(
            "False positives are normal logins flagged as risky. "
            "False negatives are takeover attempts missed."
        )

        st.plotly_chart(
            px.scatter(
                comp,
                x=fp,
                y=recall,
                color=method,
                symbol=model,
                hover_name=model,
                title="Recall versus false-positive count"
            ),
            use_container_width=True
        )


# =========================================================
# 6. PARETO OPTIMIZATION
# =========================================================

elif page == "Pareto Optimization":

    st.header("Pareto optimization")

    st.write(
        "A model is Pareto-optimal if no other model improves "
        "one selected objective without worsening another."
    )

    if pareto.empty:

        st.error(
            "results/tables/pareto_analysis.csv not found."
        )

    else:

        st.write(
            "Columns in the saved analysis:",
            ", ".join(pareto.columns.astype(str))
        )

        nums = pareto.select_dtypes(
            include="number"
        ).columns.tolist()

        nums = [
            c for c in nums
            if not any(
                t in c.lower()
                for t in ["index", "rank"]
            )
        ]

        if len(nums) >= 2:

            xcol = st.selectbox(
                "X-axis objective",
                nums,
                index=0
            )

            ycol = st.selectbox(
                "Y-axis objective",
                [
                    c for c in nums
                    if c != xcol
                ],
                index=0
            )

            flag = col(
                pareto,
                "Pareto Optimal",
                "Is Pareto",
                "Pareto",
                "Non-Dominated",
                "Non Dominated"
            )

            color = (
                flag
                or (
                    method
                    if method in pareto.columns
                    else None
                )
            )

            st.plotly_chart(
                px.scatter(
                    pareto,
                    x=xcol,
                    y=ycol,
                    color=color,
                    hover_data=list(pareto.columns),
                    title="Model trade-offs"
                ),
                use_container_width=True
            )

        table(pareto, 520)

        st.info(
            "Pareto optimality shows trade-offs; "
            "it does not automatically identify one universal winner."
        )


# =========================================================
# 7. CHI-SQUARE TEST RESULTS
# =========================================================

elif page == "Chi-square Test Results":

    st.header("Chi-square Test Results")

    st.write(
        "The Chi-square test checks whether categorical features "
        "are associated with takeover history."
    )

    if chi_square.empty:

        st.warning(
            "No Chi-square result rows were found. "
            "Check whether statistical_test_results.csv contains "
            "Chi-square results or whether a separate "
            "chi_square_test_results.csv file exists."
        )

    else:

        st.success(
            f"Loaded {len(chi_square)} Chi-square result(s)."
        )

        # Identify useful columns if they exist.
        feature_column = col(
            chi_square,
            "Feature",
            "Feature Name",
            "Variable"
        )

        p_column = col(
            chi_square,
            "P-value",
            "P Value",
            "p_value"
        )

        adjusted_p_column = col(
            chi_square,
            "Adjusted P-value",
            "BH Adjusted P-value",
            "p_value_BH",
            "FDR P-value"
        )

        statistic_column = col(
            chi_square,
            "Chi-square Statistic",
            "Chi-square",
            "Chi2 Statistic",
            "Statistic"
        )

        # Display the complete saved Chi-square results.
        st.subheader("Chi-square test result table")

        table(chi_square, 450)

        # Show a simple interpretation using adjusted p-values
        # where available; otherwise use the original p-values.
        interpretation_column = (
            adjusted_p_column
            if adjusted_p_column
            else p_column
        )

        if interpretation_column:

            results = chi_square.copy()

            results[interpretation_column] = pd.to_numeric(
                results[interpretation_column],
                errors="coerce"
            )

            results = results.dropna(
                subset=[interpretation_column]
            )

            if not results.empty:

                results["Interpretation"] = results[
                    interpretation_column
                ].apply(
                    lambda value:
                    "Statistically significant"
                    if value < 0.05
                    else "Not statistically significant"
                )

                st.subheader("Interpretation of results")

                display_columns = [
                    c for c in [
                        feature_column,
                        statistic_column,
                        p_column,
                        adjusted_p_column,
                        "Interpretation"
                    ]
                    if c and c in results.columns
                ]

                table(
                    results[display_columns],
                    400
                )

                significant_count = int(
                    (
                        results[interpretation_column] < 0.05
                    ).sum()
                )

                total_count = len(results)

                c1, c2 = st.columns(2)

                c1.metric(
                    "Significant results",
                    significant_count
                )

                c2.metric(
                    "Total tests",
                    total_count
                )

        st.caption(
            "A statistically significant result suggests an association "
            "between the categorical feature and takeover history. "
            "It does not prove that the feature causes account takeover. "
            "When available, interpret the Benjamini–Hochberg adjusted "
            "p-value to account for multiple testing."
        )

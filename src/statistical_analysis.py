
"""
RBA Project: Statistical Test Analysis

Numerical tests:
1. Welch's independent-samples t-test
2. Mann-Whitney U test

Categorical tests:
3. Chi-square test of independence
4. Fisher's exact test for suitable 2x2 tables

Effect sizes:
5. Cohen's d
6. Cliff's delta
7. Cramer's V

Multiple testing:
8. Benjamini-Hochberg correction
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import (
    ttest_ind,
    mannwhitneyu,
    chi2_contingency,
    fisher_exact,
    t as t_distribution,
)


ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "samples"
    / "current_user_history_sample.csv"
)

OUTPUT_DIR = ROOT / "results" / "tables"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "statistical_test_results.csv"

TARGET = "Is Account Takeover"
ALPHA = 0.05

NUMERIC_FEATURES = [
    "Login Hour",
    "Day of Week",
    "Day of Month",
]

CATEGORICAL_FEATURES = [
    "Country",
    "Browser Name and Version",
    "OS Name and Version",
    "Device Type",
]


def benjamini_hochberg(p_values):
    """Calculate Benjamini-Hochberg adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p_values), np.nan)

    valid = np.where(np.isfinite(p_values))[0]

    if len(valid) == 0:
        return adjusted

    values = p_values[valid]
    order = np.argsort(values)
    sorted_p = values[order]

    m = len(sorted_p)

    adjusted_sorted = sorted_p * m / np.arange(1, m + 1)
    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]
    adjusted_sorted = np.clip(adjusted_sorted, 0, 1)

    adjusted[valid[order]] = adjusted_sorted

    return adjusted


def cohens_d(group1, group2):
    """Calculate Cohen's d using pooled standard deviation."""
    n1 = len(group1)
    n2 = len(group2)

    if n1 < 2 or n2 < 2:
        return np.nan

    var1 = np.var(group1, ddof=1)
    var2 = np.var(group2, ddof=1)

    pooled_variance = (
        ((n1 - 1) * var1 + (n2 - 1) * var2)
        / (n1 + n2 - 2)
    )

    if pooled_variance <= 0:
        return np.nan

    return (
        np.mean(group1) - np.mean(group2)
    ) / np.sqrt(pooled_variance)


def cliffs_delta(group1, group2):
    """Calculate Cliff's delta using pairwise comparisons."""
    a = np.asarray(group1, dtype=float)
    b = np.asarray(group2, dtype=float)

    if len(a) == 0 or len(b) == 0:
        return np.nan

    # Limit computation for very large datasets.
    rng = np.random.default_rng(42)
    max_size = 5000

    if len(a) > max_size:
        a = rng.choice(a, max_size, replace=False)

    if len(b) > max_size:
        b = rng.choice(b, max_size, replace=False)

    greater = 0
    less = 0

    for value in a:
        greater += np.sum(value > b)
        less += np.sum(value < b)

    return (greater - less) / (len(a) * len(b))


def cramers_v(table, chi2_statistic):
    """Calculate Cramer's V."""
    n = table.to_numpy().sum()
    rows, columns = table.shape

    denominator = n * min(rows - 1, columns - 1)

    if denominator <= 0:
        return np.nan

    return np.sqrt(chi2_statistic / denominator)


def prepare_data(data):
    """Clean target and create numerical time features."""
    target_values = (
        data[TARGET]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": True,
            "false": False,
            "1": True,
            "0": False,
        })
    )

    data[TARGET] = target_values
    data = data.dropna(subset=[TARGET]).copy()
    data[TARGET] = data[TARGET].astype(bool)

    data["Login Timestamp"] = pd.to_datetime(
        data["Login Timestamp"],
        errors="coerce",
    )

    # Extract time features from the login timestamp.
    data["Login Hour"] = data["Login Timestamp"].dt.hour

    data["Day of Week"] = (
        data["Login Timestamp"].dt.day_of_week
    )

    data["Day of Month"] = (
        data["Login Timestamp"].dt.day
    )

    return data


def test_numeric(data, feature):
    """Run Welch's t-test and Mann-Whitney U test."""
    normal = pd.to_numeric(
        data.loc[data[TARGET] == False, feature],
        errors="coerce",
    ).dropna().to_numpy(dtype=float)

    takeover = pd.to_numeric(
        data.loc[data[TARGET] == True, feature],
        errors="coerce",
    ).dropna().to_numpy(dtype=float)

    if len(normal) < 2 or len(takeover) < 2:
        print("Skipping insufficient numerical feature:", feature)
        return []

    # Welch's independent-samples t-test.
    t_stat, t_p = ttest_ind(
        takeover,
        normal,
        equal_var=False,
        alternative="two-sided",
    )

    var_takeover = np.var(takeover, ddof=1)
    var_normal = np.var(normal, ddof=1)

    term1 = var_takeover / len(takeover)
    term2 = var_normal / len(normal)

    denominator = (
        term1**2 / (len(takeover) - 1)
        + term2**2 / (len(normal) - 1)
    )

    degrees_freedom = (
        (term1 + term2)**2 / denominator
        if denominator > 0
        else np.nan
    )

    mean_difference = np.mean(takeover) - np.mean(normal)
    standard_error = np.sqrt(term1 + term2)

    if np.isfinite(degrees_freedom) and standard_error > 0:
        critical_value = t_distribution.ppf(
            1 - ALPHA / 2,
            degrees_freedom,
        )

        ci_lower = (
            mean_difference - critical_value * standard_error
        )
        ci_upper = (
            mean_difference + critical_value * standard_error
        )
    else:
        ci_lower = np.nan
        ci_upper = np.nan

    # Mann-Whitney U as an additional rank-based test.
    u_stat, u_p = mannwhitneyu(
        takeover,
        normal,
        alternative="two-sided",
        method="asymptotic",
    )

    common = {
        "Feature": feature,
        "Feature Type": "Numerical",
        "Normal Count": len(normal),
        "Takeover Count": len(takeover),
        "Normal Mean": np.mean(normal),
        "Takeover Mean": np.mean(takeover),
        "Normal Median": np.median(normal),
        "Takeover Median": np.median(takeover),
        "Mean Difference (Takeover - Normal)": mean_difference,
    }

    return [
        {
            **common,
            "Test": "Welch t-test",
            "Statistic": t_stat,
            "Degrees of Freedom": degrees_freedom,
            "P-value": t_p,
            "95% CI Lower": ci_lower,
            "95% CI Upper": ci_upper,
            "Effect Size Name": "Cohen's d",
            "Effect Size": cohens_d(takeover, normal),
        },
        {
            **common,
            "Test": "Mann-Whitney U",
            "Statistic": u_stat,
            "Degrees of Freedom": np.nan,
            "P-value": u_p,
            "95% CI Lower": np.nan,
            "95% CI Upper": np.nan,
            "Effect Size Name": "Cliff's delta",
            "Effect Size": cliffs_delta(takeover, normal),
        },
    ]


def test_categorical(data, feature):
    """Run chi-square or Fisher's exact test."""
    frame = data[[feature, TARGET]].copy()

    frame[feature] = (
        frame[feature]
        .fillna("Missing")
        .astype(str)
    )

    # Combine rare categories.
    counts = frame[feature].value_counts()
    rare_categories = counts[counts < 20].index

    frame[feature] = frame[feature].where(
        ~frame[feature].isin(rare_categories),
        "Other",
    )

    table = pd.crosstab(frame[feature], frame[TARGET])

    if table.shape[0] < 2 or table.shape[1] < 2:
        print("Skipping insufficient categorical feature:", feature)
        return None

    chi2_stat, chi2_p, degrees_freedom, expected = (
        chi2_contingency(table, correction=False)
    )

    # Fisher's exact test for sparse 2x2 tables.
    if table.shape == (2, 2) and (expected < 5).any():
        statistic, p_value = fisher_exact(
            table.to_numpy(),
            alternative="two-sided",
        )
        test_name = "Fisher's exact"
        degrees_freedom = np.nan
    else:
        statistic = chi2_stat
        p_value = chi2_p
        test_name = "Chi-square"

    return {
        "Feature": feature,
        "Feature Type": "Categorical",
        "Test": test_name,
        "Statistic": statistic,
        "Degrees of Freedom": degrees_freedom,
        "P-value": p_value,
        "Normal Count": int((~frame[TARGET]).sum()),
        "Takeover Count": int(frame[TARGET].sum()),
        "Normal Mean": np.nan,
        "Takeover Mean": np.nan,
        "Normal Median": np.nan,
        "Takeover Median": np.nan,
        "Mean Difference (Takeover - Normal)": np.nan,
        "95% CI Lower": np.nan,
        "95% CI Upper": np.nan,
        "Effect Size Name": "Cramer's V",
        "Effect Size": cramers_v(table, chi2_stat),
        "Sparse Expected Cells": bool((expected < 5).any()),
        "Categories Tested": table.shape[0],
    }


def main():
    print("=" * 72)
    print("RBA PROJECT: STATISTICAL TEST ANALYSIS")
    print("=" * 72)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    data = pd.read_csv(INPUT_FILE, low_memory=False)
    data = prepare_data(data)

    print("Dataset:", INPUT_FILE.name)
    print("Total records:", len(data))
    print("Normal logins:", int((~data[TARGET]).sum()))
    print("Takeover logins:", int(data[TARGET].sum()))
    print("Significance level:", ALPHA)

    results = []

    # RTT is intentionally excluded because only one takeover
    # record has a valid RTT value in this sample.
    print(
        "\nSkipping RTT comparison: insufficient valid "
        "takeover observations."
    )

    for feature in NUMERIC_FEATURES:
        results.extend(test_numeric(data, feature))

    for feature in CATEGORICAL_FEATURES:
        result = test_categorical(data, feature)

        if result is not None:
            results.append(result)

    results_df = pd.DataFrame(results)

    # Correct all p-values together across the tests performed.
    results_df["Adjusted P-value (BH)"] = (
        benjamini_hochberg(results_df["P-value"])
    )

    results_df["Significant at 0.05 (adjusted)"] = (
        results_df["Adjusted P-value (BH)"] < ALPHA
    )

    results_df.to_csv(OUTPUT_FILE, index=False)

    display_columns = [
        "Feature",
        "Test",
        "Statistic",
        "Degrees of Freedom",
        "P-value",
        "Adjusted P-value (BH)",
        "Effect Size Name",
        "Effect Size",
        "Significant at 0.05 (adjusted)",
    ]

    print("\nSTATISTICAL TEST RESULTS")
    print(results_df[display_columns].to_string(index=False))

    print("\nSaved results to:")
    print(OUTPUT_FILE)

    print("\nIMPORTANT NOTES")
    print("1. Adjusted p-value below 0.05 indicates significance.")
    print("2. RTT was not tested due to insufficient valid data.")
    print("3. Login Hour and Day of Week are cyclical variables.")
    print("4. Repeated logins from the same user may violate")
    print("   the independence assumption of these tests.")
    print("5. Statistical association does not prove causation.")


if __name__ == "__main__":
    main()

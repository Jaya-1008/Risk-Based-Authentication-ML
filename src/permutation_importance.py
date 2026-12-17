
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.utils import check_random_state



PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "results" / "model_metrics" / "user_level__random_forest.joblib"

FEATURES_PATH = (   
    PROJECT_ROOT / "data" / "processed" / "model_data"
    / "features_user_level.csv"
)

X_TEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "model_data"
    / "X_test_user_level.npz"
)

Y_TEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "model_data"
    / "y_test_common.csv"
)

TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

TABLE_DIR = PROJECT_ROOT / "results" / "tables"
FIGURE_DIR = PROJECT_ROOT / "results" / "figures"

OUTPUT_CSV = TABLE_DIR / "permutation_importance_user_level_rf.csv"
OUTPUT_PNG = FIGURE_DIR / "permutation_importance_user_level_rf.png"

TOP_N = 20
N_REPEATS = 3
RANDOM_STATE = 42

# Keep every test row if possible so the rare takeover cases
# are not accidentally removed by random sampling.
MAX_TEST_ROWS = 39470


# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def get_positive_probabilities(model, X):
    """Return probabilities or decision scores for the positive class."""

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

        if probabilities.ndim == 2:
            classes = getattr(model, "classes_", None)

            if classes is not None:
                positive_indices = np.where(
                    np.asarray(classes) == 1
                )[0]

                if len(positive_indices) > 0:
                    return probabilities[:, positive_indices[0]]

            return probabilities[:, -1]

        return probabilities

    if hasattr(model, "decision_function"):
        return model.decision_function(X)

    raise ValueError(
        "The model must support predict_proba() "
        "or decision_function()."
    )


def calculate_average_precision(model, X, y):
    """Calculate Average Precision for takeover detection."""

    scores = get_positive_probabilities(model, X)

    return average_precision_score(y, scores)


def main():

    print("=" * 70)
    print("RBA PERMUTATION IMPORTANCE ANALYSIS")
    print("=" * 70)

    warnings.filterwarnings(
        "ignore",
        category=UserWarning
    )

    # -----------------------------------------------------
    # 1. CHECK FILES
    # -----------------------------------------------------

    required_files = [
        MODEL_PATH,
        FEATURES_PATH,
        X_TEST_PATH,
        Y_TEST_PATH
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"Required file not found:\n{file_path}"
            )

    # -----------------------------------------------------
    # 2. LOAD EXISTING MODEL AND TEST DATA
    # -----------------------------------------------------

    print("\nLoading existing Random Forest model...")

    model = joblib.load(MODEL_PATH)

    X_test = load_npz(X_TEST_PATH).tocsr()

    feature_df = pd.read_csv(FEATURES_PATH)

    y_df = pd.read_csv(Y_TEST_PATH)

    # Find the target column.
    possible_target_names = [
        "Account Takeover",
        "Account Takeover True",
        "target",
        "label",
        "y"
    ]

    target_column = next(
        (
            col for col in possible_target_names
            if col in y_df.columns
        ),
        None
    )

    if target_column is None:
        if y_df.shape[1] == 1:
            target_column = y_df.columns[0]
        else:
            raise ValueError(
                "Could not identify the target column in "
                f"{Y_TEST_PATH.name}. Columns found: "
                f"{list(y_df.columns)}"
            )

    y_test = y_df[target_column].to_numpy()

    # Convert Boolean or textual labels into 0 and 1.
    if y_test.dtype.kind in ("U", "S", "O"):
        text_labels = pd.Series(y_test).astype(str).str.strip().str.lower()

        mapping = {
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "yes": 1,
            "no": 0
        }

        y_test = text_labels.map(mapping).to_numpy()

        if pd.isna(y_test).any():
            raise ValueError(
                "Target column contains unrecognized labels."
            )

    y_test = np.asarray(y_test, dtype=np.int32)

    # -----------------------------------------------------
    # 3. VALIDATE DATA DIMENSIONS
    # -----------------------------------------------------

    feature_names = feature_df.iloc[:, 0].astype(str).tolist()

    if len(feature_names) != X_test.shape[1]:
        raise ValueError(
            "Feature-name count does not match test matrix.\n"
            f"Feature names: {len(feature_names)}\n"
            f"Matrix columns: {X_test.shape[1]}"
        )

    if X_test.shape[0] != len(y_test):
        raise ValueError(
            "Test matrix and target lengths do not match.\n"
            f"X rows: {X_test.shape[0]}\n"
            f"y rows: {len(y_test)}"
        )

    expected_features = getattr(
        model,
        "n_features_in_",
        X_test.shape[1]
    )

    if X_test.shape[1] != expected_features:
        raise ValueError(
            "The model and test matrix have different feature counts.\n"
            f"Model expects: {expected_features}\n"
            f"Test matrix has: {X_test.shape[1]}"
        )

    print(f"Test records: {X_test.shape[0]:,}")
    print(f"Normal records: {(y_test == 0).sum():,}")
    print(f"Takeover records: {(y_test == 1).sum():,}")
    print(f"Total encoded features: {X_test.shape[1]}")

    if len(np.unique(y_test)) < 2:
        raise ValueError(
            "The test labels must contain both normal and takeover records."
        )

    # -----------------------------------------------------
    # 4. SELECT TOP FEATURES USING EXISTING RF IMPORTANCE
    # -----------------------------------------------------

    if not hasattr(model, "feature_importances_"):
        raise ValueError(
            "The loaded model does not provide feature_importances_."
        )

    built_in_importance = np.asarray(model.feature_importances_)

    if len(built_in_importance) != len(feature_names):
        raise ValueError(
            "The model's feature importance length does not "
            "match the feature names."
        )

    initial_ranking = pd.DataFrame({
        "Feature": feature_names,
        "Built_in_Importance": built_in_importance
    })

    initial_ranking = initial_ranking.sort_values(
        "Built_in_Importance",
        ascending=False
    )

    selected_features = initial_ranking.head(TOP_N).copy()

    selected_names = selected_features["Feature"].tolist()

    selected_indices = [
        feature_names.index(name)
        for name in selected_names
    ]

    print(f"\nFeatures selected for testing: {len(selected_indices)}")
    print(f"Shuffles per feature: {N_REPEATS}")

    # -----------------------------------------------------
    # 5. OPTIONAL ROW LIMIT
    # -----------------------------------------------------

    # Stratified sampling preserves the approximate class ratio.
    # When the full test set fits the limit, use every row.
    if X_test.shape[0] > MAX_TEST_ROWS:
        all_indices = np.arange(X_test.shape[0])

        chosen_indices, _ = train_test_split(
            all_indices,
            train_size=MAX_TEST_ROWS,
            random_state=RANDOM_STATE,
            stratify=y_test
        )

        chosen_indices = np.sort(chosen_indices)

        X_eval = X_test[chosen_indices]
        y_eval = y_test[chosen_indices]
    else:
        X_eval = X_test
        y_eval = y_test

    print(f"Records used for evaluation: {X_eval.shape[0]:,}")

    # -----------------------------------------------------
    # 6. BASELINE AVERAGE PRECISION
    # -----------------------------------------------------

    print("\nCalculating baseline Average Precision...")

    baseline_ap = calculate_average_precision(
        model,
        X_eval,
        y_eval
    )

    print(f"Baseline Average Precision: {baseline_ap:.6f}")

    # -----------------------------------------------------
    # 7. PERMUTATION IMPORTANCE
    # -----------------------------------------------------

    # IMPORTANT:
    # Keep all model input columns. Only shuffle one selected
    # column at a time. This prevents the 370-vs-20 mismatch.

    rng = check_random_state(RANDOM_STATE)

    importance_records = []

    print("\nCalculating permutation importance...")
    print("This may take some time.")

    for count, feature_index in enumerate(selected_indices, start=1):

        feature_name = feature_names[feature_index]

        importance_drops = []

        # Extract one sparse column as a dense vector.
        original_column = (
            X_eval[:, feature_index]
            .toarray()
            .ravel()
        )

        for repeat in range(N_REPEATS):

            shuffled_column = original_column.copy()
            rng.shuffle(shuffled_column)

            # Copy the FULL matrix; the model still receives
            # all 370 columns in the original order.
            X_permuted = X_eval.tolil(copy=True)

            X_permuted[:, feature_index] = (
                shuffled_column.reshape(-1, 1)
            )

            X_permuted = X_permuted.tocsr()

            permuted_ap = calculate_average_precision(
                model,
                X_permuted,
                y_eval
            )

            importance_drop = baseline_ap - permuted_ap

            importance_drops.append(importance_drop)

        mean_drop = float(np.mean(importance_drops))
        std_drop = float(np.std(importance_drops, ddof=1)) if N_REPEATS > 1 else 0.0

        importance_records.append({
            "Feature": feature_name,
            "Built_in_Importance": float(
                built_in_importance[feature_index]
            ),
            "Permutation_Importance_Mean": mean_drop,
            "Permutation_Importance_Std": std_drop,
            "Baseline_Average_Precision": baseline_ap,
            "Repeats": N_REPEATS
        })

        print(
            f"[{count:02d}/{len(selected_indices)}] "
            f"{feature_name}: "
            f"{mean_drop:.6f}"
        )

    # -----------------------------------------------------
    # 8. SAVE RESULTS
    # -----------------------------------------------------

    results = pd.DataFrame(importance_records)

    results = results.sort_values(
        "Permutation_Importance_Mean",
        ascending=False
    ).reset_index(drop=True)

    results.insert(
        0,
        "Permutation_Rank",
        np.arange(1, len(results) + 1)
    )

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    results.to_csv(OUTPUT_CSV, index=False)

    print(f"\nCSV saved to:\n{OUTPUT_CSV}")

    # -----------------------------------------------------
    # 9. CREATE BAR CHART
    # -----------------------------------------------------

    plot_data = results.sort_values(
        "Permutation_Importance_Mean",
        ascending=True
    )

    figure_height = max(7, len(plot_data) * 0.38)

    plt.figure(figsize=(12, figure_height))

    plt.barh(
        plot_data["Feature"],
        plot_data["Permutation_Importance_Mean"],
        xerr=plot_data["Permutation_Importance_Std"],
        capsize=3
    )

    plt.axvline(
        x=0,
        linewidth=1
    )

    plt.xlabel(
        "Decrease in Average Precision after permutation"
    )

    plt.ylabel("Encoded feature")

    plt.title(
        "Permutation Importance - User-Level Random Forest"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PNG,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"Plot saved to:\n{OUTPUT_PNG}")

    # -----------------------------------------------------
    # 10. DISPLAY FINAL RANKING
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("TOP FEATURES BY PERMUTATION IMPORTANCE")
    print("=" * 70)

    print(
        results[
            [
                "Permutation_Rank",
                "Feature",
                "Permutation_Importance_Mean",
                "Permutation_Importance_Std"
            ]
        ].to_string(index=False)
    )

    print("\nAnalysis completed successfully.")

    print(
        "\nInterpretation: a larger positive importance means "
        "shuffling that feature reduced Average Precision more. "
        "A value near zero suggests little measured impact in "
        "this evaluation; a negative value can occur."
    )

    print(
        "\nCaution: the common test set has only 29 takeover cases. "
        "Importance estimates may be unstable and should not be "
        "treated as definitive evidence."
    )


if __name__ == "__main__":
    main()

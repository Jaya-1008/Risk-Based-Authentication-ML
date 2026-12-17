from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
METRICS = ROOT / "results" / "model_metrics"

required = [
    "model_comparison_results.csv", "brier_score_results.csv",
    "cluster_bootstrap_results.csv", "pareto_analysis.csv",
    "feature_importance_user_level_rf.csv", "permutation_importance_user_level_rf.csv",
    "paired_classifier_tests.csv", "paired_takeover_detection_tests.csv",
    "statistical_test_results.csv"
]
issues = []
print("=" * 68)
print("RBA DASHBOARD OUTPUT VALIDATION")
print("=" * 68)
for name in required:
    p = TABLES / name
    ok = p.exists() and p.stat().st_size > 0
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    if not ok:
        issues.append(f"Missing or empty: {name}")

p = TABLES / "model_comparison_results.csv"
if p.exists():
    df = pd.read_csv(p)
    print(f"\nModel rows: {len(df)}")
    if len(df) != 20:
        issues.append(f"Expected 20 model rows, found {len(df)}")
    else:
        print("[PASS] 20 model combinations")
    if all(c in df.columns for c in ["Sampling Method", "Model"]):
        ndup = int(df.duplicated(["Sampling Method", "Model"]).sum())
        print(f"[{'PASS' if ndup == 0 else 'FAIL'}] Duplicate combinations: {ndup}")
        if ndup:
            issues.append(f"{ndup} duplicate combinations")
    ap = "Average Precision (PR-AUC)"
    if ap in df.columns:
        vals = pd.to_numeric(df[ap], errors="coerce")
        invalid = int((~vals.between(0, 1)).sum())
        print(f"[{'PASS' if invalid == 0 else 'FAIL'}] Average Precision range: {invalid} invalid")
        if invalid:
            issues.append(f"{invalid} invalid AP values")
        if vals.notna().any():
            row = df.loc[vals.idxmax()]
            print(f"Highest AP: {row.get('Sampling Method')} / {row.get('Model')} = {float(row[ap]):.6f}")
    cm = ["True Negatives", "False Positives", "False Negatives", "True Positives"]
    if all(c in df.columns for c in cm):
        totals = df[cm].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        invalid = int((totals != 39470).sum())
        print(f"[{'PASS' if invalid == 0 else 'FAIL'}] Confusion totals = 39,470: {invalid} mismatches")
        if invalid:
            issues.append(f"{invalid} confusion totals mismatch")

p = TABLES / "brier_score_results.csv"
if p.exists():
    df = pd.read_csv(p)
    if "Brier Score" in df.columns:
        vals = pd.to_numeric(df["Brier Score"], errors="coerce")
        valid = vals.dropna()
        invalid = int((~valid.between(0, 1)).sum())
        print(f"\n[{'PASS' if invalid == 0 else 'FAIL'}] Brier score range: {invalid} invalid")
        if invalid:
            issues.append(f"{invalid} invalid Brier scores")
        if not valid.empty:
            row = df.loc[valid.idxmin()]
            print(f"Lowest Brier: {row.get('Sampling Method')} / {row.get('Model')} = {float(row['Brier Score']):.6f}")

print(f"\nPNG figures: {len(list(FIGURES.glob('*.png'))) if FIGURES.exists() else 0}")
print(f"Saved joblib models: {len(list(METRICS.glob('*.joblib'))) if METRICS.exists() else 0}")
print("\n" + "=" * 68)
print(f"VALIDATION: {'PASSED' if not issues else f'{len(issues)} ISSUE(S)'}")
for issue in issues:
    print(" -", issue)
print("=" * 68)

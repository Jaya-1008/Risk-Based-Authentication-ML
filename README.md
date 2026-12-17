# Risk-Based Authentication (RBA) Using Machine Learning

## 1. Project Overview

This project focuses on detecting potential account takeover attempts using machine learning techniques. It uses login history data to identify suspicious login activities and compare different sampling methods and classification models.

The project also includes exploratory data analysis, model evaluation, statistical analysis, Pareto optimization, and an interactive Streamlit dashboard to visualize and compare the results.

## 2. Objectives

- Analyze login data and identify patterns associated with account takeover.
- Perform data cleaning and exploratory data analysis.
- Compare different sampling methods for handling imbalanced data.
- Train and evaluate multiple machine learning models.
- Evaluate models using Precision, Recall, F1 Score, Average Precision (PR-AUC), and Brier Score where supported.
- Analyze feature importance and statistical significance.
- Apply Pareto optimization to compare competing model objectives.
- Present the findings through an interactive dashboard.

## 3. Dataset

The project uses a synthetic Norwegian Single Sign-On (SSO) login dataset containing login attempts from multiple users.

The working dataset used for model experiments contains 4,787 records and 17 columns, representing selected account takeover and normal-user login histories.

The common evaluation test set contains 39,470 records, including 29 account takeover records. This demonstrates the challenge of detecting rare events in highly imbalanced data.

## 4. Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Joblib
- Visual Studio Code

## 5. Project Structure

```text
RBA_FDS_Project/
├── src/                         # Project Python scripts
├── data/                        # Dataset files
├── results/
│   ├── tables/                  # Evaluation and analysis CSV files
│   ├── figures/                 # Generated plots and visualizations
│   └── model_metrics/           # Saved models and model outputs
├── dashboard.py                 # Interactive Streamlit dashboard
├── validate_dashboard_outputs.py
└── README.md                    # Project documentation
```

The exact contents of the folders may vary depending on the files included in the final submission.

## 6. Methodology

1. Load and validate the existing dataset.
2. Perform data preprocessing and exploratory data analysis.
3. Prepare training data using different sampling methods.
4. Train and compare machine learning classification models.
5. Evaluate model performance using appropriate metrics.
6. Analyze feature importance and model differences.
7. Estimate uncertainty using user-cluster bootstrap confidence intervals.
8. Compare models using Pareto optimization.
9. Visualize the saved results using the Streamlit dashboard.
10. Validate the generated output files.

## 7. Model Evaluation

The project uses the following evaluation measures:

- **Average Precision (PR-AUC):** Evaluates precision-recall performance, particularly useful for imbalanced classification.
- **Precision:** Measures how many predicted takeover attempts are actually takeovers.
- **Recall:** Measures how many actual takeover attempts are detected.
- **F1 Score:** Balances precision and recall.
- **Brier Score:** Evaluates the accuracy of predicted probabilities for models that support probability estimation.
- **Confusion Matrix:** Summarizes true positives, true negatives, false positives, and false negatives.

## 8. Interactive Dashboard

The Streamlit dashboard presents the saved project outputs, including dataset summaries, exploratory analysis, sampling comparisons, model performance, takeover detection, Pareto optimization, feature importance, statistical analysis, figures, and output validation.

The dashboard reads the existing results and does not retrain the models when opened.

## 9. How to Run the Dashboard

### Prerequisites

Install Python and the packages required by the project.

From the project root directory, install the dependencies listed in `requirements.txt` if that file is included:

```bash
pip install -r requirements.txt
```

If `requirements.txt` is not included, install the required packages listed in the project scripts and environment.

### Start the dashboard

```bash
python -m streamlit run dashboard.py
```

Streamlit will display a local URL, usually:

```text
http://localhost:8501
```

Open the URL in a browser to explore the dashboard.

## 10. Output Validation

Run the validation script from the project root:

```bash
python validate_dashboard_outputs.py
```

This checks the availability and consistency of important result tables, evaluation metrics, saved figures, and model files.

## 11. Limitations

- Account takeover attempts are rare compared with normal login activity.
- The evaluation test set contains only a small number of positive takeover records, which can lead to uncertainty in performance estimates.
- A model with high recall may also produce many false positives.
- Results from synthetic login data may not fully represent real-world authentication environments.
- Statistical comparisons must be interpreted carefully because multiple login records can belong to the same user.

## 12. Conclusion

This project demonstrates a machine learning workflow for risk-based authentication using login history data. It compares sampling methods and classification models, evaluates takeover detection performance, investigates model trade-offs, and presents the findings through an interactive dashboard.

The project highlights the importance of evaluating rare-event classifiers using multiple metrics rather than relying only on accuracy.

# Risk-Based Authentication (RBA) Using Machine Learning

## 1. Project Overview

Risk-Based Authentication (RBA) is a machine learning-based approach for identifying potentially suspicious login attempts and detecting account takeover (ATO) activities.

This project analyzes login history data from a synthetic Norwegian Single Sign-On (SSO) dataset to investigate patterns associated with account takeover attempts.

The project explores data preprocessing, exploratory data analysis, different sampling techniques, machine learning classification models, statistical analysis, and model evaluation. It also includes a Streamlit dashboard for interactively exploring the generated results.

## 2. Project Objectives

- Analyze login activity and identify patterns associated with account takeover attempts.
- Perform data cleaning, preprocessing, and exploratory data analysis.
- Investigate class imbalance in the authentication dataset.
- Compare different sampling techniques.
- Train and evaluate multiple machine learning classification models.
- Evaluate models using Precision, Recall, F1-score, Average Precision (PR-AUC), and Brier Score.
- Analyze feature importance and statistical test results.
- Apply Pareto analysis to compare model performance.
- Develop an interactive Streamlit dashboard to present the results.

## 3. Dataset Description

The project uses a synthetic Norwegian SSO login dataset containing authentication-related information.

The working dataset includes selected login histories from takeover and normal-user accounts.

**Dataset details used in the project:**
- Working dataset: 4,787 records with 17 columns.
- The working data contains selected takeover and normal-user login histories.
- A common evaluation test set contains 39,470 records, including 29 account takeover records.
- The dataset has a highly imbalanced target variable, making account takeover detection a challenging classification problem.

The original dataset archive and certain large intermediate CSV files are excluded from this GitHub repository because of their file sizes.

## 4. Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Model Storage | Joblib |
| Development Environment | Visual Studio Code |

## 5. Project Structure

```text
RBA_FDS_Project/
│
├── data/
│   ├── original/
│   ├── processed/
│   │   └── model_data/
│   └── samples/
│
├── results/
│   ├── figures/
│   ├── model_metrics/
│   └── tables/
│
├── src/
│   ├── audit_attack_ip.py
│   ├── audit_features.py
│   ├── audit_takeovers.py
│   ├── brier_score_analysis.py
│   ├── check_data_quality.py
│   ├── cluster_bootstrap.py
│   ├── create_common_split.py
│   ├── descriptive_statistics.py
│   ├── eda_analysis.py
│   ├── feature_importance.py
│   ├── paired_classifier_tests.py
│   ├── pareto_analysis.py
│   ├── permutation_importance.py
│   ├── prepare_model_data.py
│   ├── prepare_training_datasets.py
│   ├── preprocess_data.py
│   ├── random_undersampling.py
│   ├── statistical_analysis.py
│   ├── stratified_random_sampling.py
│   ├── train_and_evaluate_models.py
│   ├── user_level_sampling.py
│   └── ...
│
├── check_numeric_features.py
├── check_rtt.py
├── dashboard.py
├── validate_dashboard_outputs.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 6. Methodology

The project follows these major steps:

1. **Data Loading and Inspection:** Load the login dataset and inspect its structure, data types, and quality.

2. **Data Preprocessing:** Handle missing values, prepare features, and create datasets for model development.

3. **Exploratory Data Analysis:** Examine class distribution, login activity, device information, missing values, and other relevant patterns.

4. **Sampling Techniques:** Explore different approaches, including:
   - Random Undersampling
   - Stratified Random Sampling
   - User-Level Sampling
   - Current User History Sampling

5. **Model Training:** Train and compare multiple classification algorithms:
   - Logistic Regression
   - Decision Tree
   - Random Forest
   - Linear SVM
   - Gradient Boosting

6. **Model Evaluation:** Evaluate the models using multiple classification and probability-based metrics.

7. **Statistical Analysis:** Perform statistical comparisons, feature importance analysis, and user-cluster bootstrap analysis.

8. **Pareto Analysis:** Compare model performance across evaluation criteria.

9. **Dashboard Development:** Present the saved project results through an interactive Streamlit dashboard.

## 7. Model Evaluation Metrics

The project uses multiple evaluation metrics because accuracy alone may not adequately represent performance on a highly imbalanced dataset.

| Metric | Purpose |
|---|---|
| Precision | Measures how many predicted takeover attempts are actually positive. |
| Recall | Measures how many actual takeover attempts are detected. |
| F1-score | Provides a balance between precision and recall. |
| Average Precision (PR-AUC) | Evaluates performance across the precision-recall curve. |
| Brier Score | Measures the accuracy of predicted probabilities. |
| Confusion Matrix | Shows correct and incorrect classification results. |

## 8. Results and Analysis

The project generates visualizations and analytical outputs to support model comparison and interpretation.

**Figures include:**
- Original class imbalance
- Sampling method comparison
- Missing-value analysis
- Device and browser distributions
- Model precision, recall, F1-score, and Average Precision
- Confusion matrix
- Login activity by hour and weekday
- Feature importance
- Permutation importance
- Correlation analysis
- Pareto analysis
- Statistical analysis visualizations

**Saved outputs include:**
- Model comparison reports
- Confusion matrices
- Feature importance tables
- Statistical test results
- Sampling validation reports
- Model metrics and serialized model files

These outputs are stored in the `results/` directory.

## 9. Interactive Streamlit Dashboard

The project includes an interactive dashboard developed using Streamlit.

The dashboard allows users to explore the generated analysis and model evaluation results through visualizations and summary information.

The dashboard reads previously generated project outputs. It does not retrain the machine learning models when launched.

## 10. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Jaya-1008/Risk-Based-Authentication-ML.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Risk-Based-Authentication-ML
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Dashboard

```bash
python -m streamlit run dashboard.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

**Note:** The original dataset archive and certain large intermediate datasets are not included in this repository. The dashboard requires the relevant saved output files to be available in their expected project directories.

## 11. Output Validation

A separate validation script is included to check whether the dashboard's required output files are available.

Run:

```bash
python validate_dashboard_outputs.py
```

## 12. Limitations

- Account takeover attempts are rare compared with normal login activity.
- The common evaluation test set contains a limited number of positive takeover records.
- Model performance can be affected by class imbalance.
- High recall may also result in more false-positive predictions.
- The project uses synthetic login data, so results may not fully represent real-world authentication environments.
- User-level grouping is considered during analysis to account for multiple login records belonging to the same user.

## 13. Conclusion

This project demonstrates a machine learning workflow for investigating account takeover detection using login history data.

It combines data preprocessing, exploratory analysis, sampling techniques, classification models, statistical evaluation, and interactive visualization.

By comparing multiple models and evaluation metrics, the project explores the challenges of detecting rare account takeover events in an imbalanced authentication dataset.

## 14. Future Enhancements

- Evaluate the approach using additional real-world authentication datasets.
- Explore advanced anomaly detection techniques.
- Improve model performance on rare takeover events.
- Add more interactive dashboard features.
- Investigate deployment possibilities for real-time risk assessment.

## 15. Contributors

This project was developed as part of the Foundations of Data Science coursework at Amrita Vishwa Vidyapeetham, Bengaluru.

---

**Course:** Foundations of Data Science  
**Institution:** Amrita Vishwa Vidyapeetham, Bengaluru  
**Project:** Risk-Based Authentication Using Machine Learning
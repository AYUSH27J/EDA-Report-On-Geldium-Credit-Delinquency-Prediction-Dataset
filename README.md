# Geldium Credit Delinquency Prediction

> **Tata iQ Analytics Project — May 2025**
> Predictive modelling and collections strategy for Geldium's credit portfolio.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Dataset](#dataset)
- [Tasks Summary](#tasks-summary)
  - [Task 1 — Exploratory Data Analysis](#task-1--exploratory-data-analysis)
  - [Task 2 — Predictive Model Plan](#task-2--predictive-model-plan)
  - [Task 3 — Business Summary & Collections Strategy](#task-3--business-summary--collections-strategy)
- [Model Overview](#model-overview)
- [Key Findings](#key-findings)
- [Evaluation Metrics](#evaluation-metrics)
- [Ethical & Responsible AI](#ethical--responsible-ai)
- [How to Use](#how-to-use)
- [Dependencies](#dependencies)
- [Glossary](#glossary)

---

## Project Overview

Geldium, a consumer credit provider, engaged Tata iQ to analyse its customer dataset and develop a predictive framework for identifying customers at risk of credit delinquency — before delinquency occurs. The goal is to enable the Collections team to intervene early, reduce write-offs, and deploy limited resources to the highest-risk accounts.

**Scope:** 500 customer records · 19 variables · 6 months of payment history · Binary delinquency target (16% positive class)

---

## Repository Structure

```
geldium-delinquency-prediction/
│
├── data/
│   └── Delinquency_prediction_dataset.xlsx   # Raw customer dataset (500 records, 19 columns)
│
├── reports/
│   ├── EDA_Summary_Report_Geldium.docx        # Task 1: Full EDA report
│   ├── Task2_ModelPlan_Geldium.docx           # Task 2: Predictive model plan
│   ├── Task3_BusinessSummaryReport_Geldium.docx  # Task 3: Business summary
│   └── Geldium_Full_Analytics_Report.docx     # Consolidated full report (all tasks)
│
├── presentations/
│   └── Geldium_AI_Collections_Strategy.pptx  # Executive slide deck
│
└── README.md                                  # This file
```

---

## Dataset

| Attribute | Detail |
|---|---|
| **Records** | 500 customer accounts |
| **Columns** | 19 variables |
| **Target Variable** | `Delinquent_Account` (0 = non-delinquent, 1 = delinquent) |
| **Class Balance** | 84% non-delinquent · 16% delinquent (imbalanced) |
| **Payment History** | 6 months (`Month_1` through `Month_6`) |

### Variable Types

| Type | Variables |
|---|---|
| Numerical (8) | `Age`, `Income`, `Credit_Score`, `Credit_Utilization`, `Missed_Payments`, `Loan_Balance`, `Debt_to_Income_Ratio`, `Account_Tenure` |
| Categorical (4) | `Employment_Status`, `Credit_Card_Type`, `Location`, `Customer_ID` |
| Ordinal/Monthly (6) | `Month_1` – `Month_6` (values: `On-time`, `Late`, `Missed`) |

### Data Quality Issues Identified

| Issue | Column | Count | Treatment |
|---|---|---|---|
| Missing values | `Income` | 39 (7.8%) | Median imputation |
| Missing values | `Loan_Balance` | 29 (5.8%) | Segment-level median by `Credit_Card_Type` |
| Missing values | `Credit_Score` | 2 (0.4%) | Mean imputation |
| Inconsistent encoding | `Employment_Status` | 6 apparent categories | Standardise to 4 valid labels |
| Out-of-range values | `Credit_Utilization` | 4 records (>1.0) | Validate and cap at 1.0 |

---

## Tasks Summary

### Task 1 — Exploratory Data Analysis

**File:** `reports/EDA_Summary_Report_Geldium.docx`

Examined all 19 variables for data quality, missing values, and correlation with the delinquency target. Key findings:

- No single numeric variable shows strong linear correlation with delinquency — confirming the need for a non-linear model.
- `Missed_Payments` exhibits a **non-monotonic pattern**: risk peaks at 5 missed payments (22.1% delinquency), then drops at 6 (11.5%) — likely due to account closure before formal delinquency classification.
- `Credit_Score` shows an unexpected **positive** correlation (+0.035) — possibly due to score lag or interaction effects with `Income` and `Loan_Balance`.
- `Credit_Utilization` has a **threshold effect** in Q2 and Q4, best captured by tree-based models.
- Class imbalance (84:16) requires SMOTE or class-weight adjustment during training.

**GenAI tools** were used to accelerate pattern detection, suggest imputation strategies, and validate findings. All prompts and outputs are documented in the EDA report.

---

### Task 2 — Predictive Model Plan

**File:** `reports/Task2_ModelPlan_Geldium.docx`

Designed a Random Forest Classifier pipeline for predicting delinquency probability per customer.

**Top 5 Features:**

1. `Missed_Payments` — direct behavioural signal of financial stress
2. `Credit_Utilization` — over-reliance on credit
3. `Debt_to_Income_Ratio` — repayment capacity affordability indicator
4. `Credit_Score` — industry-standard creditworthiness composite
5. `Payment_Risk_Score` — engineered feature: count of `Late` + `Missed` across `Month_1`–`Month_6`

**Model Workflow (summary):**

```
1. Load dataset (500 records, 19 columns)
2. Clean: standardise Employment_Status; cap Credit_Utilization at 1.0
3. Impute: median for Income & Loan_Balance; mean for Credit_Score
4. Engineer: Payment_Risk_Score = Late + Missed count across Month_1–Month_6
5. Encode: one-hot encode Employment_Status, Credit_Card_Type, Location
6. Split: 80% train / 20% test; apply SMOTE to training set
7. Train: RandomForestClassifier(n_estimators=100, max_depth=10, class_weight='balanced')
8. Score: generate probability scores (0.0–1.0) per customer
9. Classify: threshold = 0.5 → Delinquent (1) or Non-Delinquent (0)
10. Evaluate: AUC-ROC, F1, Recall, fairness checks
```

---

### Task 3 — Business Summary & Collections Strategy

**File:** `reports/Task3_BusinessSummaryReport_Geldium.docx`

Translated predictive insights into an actionable collections strategy for Geldium's Head of Collections.

**Top 3 Risk Factors:**

| Risk Factor | Threshold | Delinquency Rate |
|---|---|---|
| Debt-to-Income Ratio | DTI > 0.40 | 18.9% (vs 15.5% below threshold) |
| Missed Payments | 5 or more | 17.1% |
| Credit Card Type | Business / Student | 21.3% / 17.9% |

**SMART Recommendation:** Introduce a proactive outreach programme targeting customers with DTI > 0.40 and 2+ missed payments, offering structured repayment plans — with a target of reducing 90-day delinquency in this segment by **15% within 6 months**.

---

## Model Overview

| Parameter | Value |
|---|---|
| **Algorithm** | Random Forest Classifier |
| **Number of trees** | 100 |
| **Max depth** | 10 |
| **Class weighting** | `balanced` |
| **Imbalance handling** | SMOTE on training set |
| **Output** | Probability score (0.0–1.0) per customer |
| **Decision threshold** | 0.5 (configurable) |
| **Library** | scikit-learn |

---

## Key Findings

| Finding | Insight | Implication |
|---|---|---|
| DTI > 0.40 | 22% higher delinquency likelihood | Primary trigger for early outreach |
| Missed Payments = 5 | Highest delinquency rate (22.1%) — drops at 6 | Intervene before account reaches write-off stage |
| Business card holders | 21.3% delinquency rate (highest by card type) | Segment-specific repayment support |
| Los Angeles vs New York | 19.6% vs 12.0% delinquency rate | Audit for geographic bias before deployment |
| Unemployed customers | 19.4% delinquency rate | Apply fairness checks; require human review |

---

## Evaluation Metrics

Because the dataset is imbalanced, accuracy alone is misleading. Primary metrics are:

| Metric | Target | Rationale |
|---|---|---|
| **AUC-ROC** | ≥ 0.75 | Measures discrimination ability across all thresholds |
| **F1 Score** | ≥ 0.60 (minority class) | Balances precision and recall for imbalanced data |
| **Recall** | ≥ 0.70 | Prioritised — missing a delinquent customer is costlier than a false alarm |
| **Precision** | Monitor | Ensures intervention resources aren't wasted on false positives |
| **Accuracy** | Reported, not primary | Sanity check only — misleading at 84:16 split |

### Model Retraining Triggers

- AUC-ROC drops below **0.70** on new batches
- Recall on delinquent class falls below **0.65**
- Fairness disparity exceeds **10 percentage points** between any two groups
- Business definition of delinquency changes (e.g., 30 → 60 days overdue)

---

## Ethical & Responsible AI

| Principle | Implementation |
|---|---|
| **Transparency** | Customers informed when automated analysis affects decisions |
| **Human oversight** | Model output is a prioritisation tool — agents retain full discretion |
| **Fairness audits** | Demographic parity and equal opportunity checks by location and employment status |
| **Explainability** | SHAP values for individual prediction explanations |
| **Data privacy** | Only consented data used; reviewed against Geldium's retention policies |
| **Ongoing monitoring** | Quarterly performance and fairness metric reviews |

### Known Fairness Risks

- **Geographic bias:** Los Angeles customers show 19.6% vs 12.0% in New York. If `Location` is used as a raw feature, it may proxy for socioeconomic factors unrelated to individual behaviour.
- **Employment stigma:** Unemployed customers (19.4% delinquency) may be disproportionately flagged, requiring mandatory human review before any collections action.

---

## How to Use

### 1. Prepare the Data

```python
import pandas as pd
from sklearn.preprocessing import LabelEncoder

df = pd.read_excel("data/Delinquency_prediction_dataset.xlsx")

# Standardise Employment_Status
df["Employment_Status"] = df["Employment_Status"].str.strip().str.title()
df["Employment_Status"] = df["Employment_Status"].replace({"Emp": "Employed"})

# Cap Credit_Utilization
df["Credit_Utilization"] = df["Credit_Utilization"].clip(upper=1.0)

# Impute missing values
df["Income"].fillna(df["Income"].median(), inplace=True)
df["Credit_Score"].fillna(df["Credit_Score"].mean(), inplace=True)
df["Loan_Balance"] = df.groupby("Credit_Card_Type")["Loan_Balance"].transform(
    lambda x: x.fillna(x.median())
)
```

### 2. Engineer Features

```python
payment_cols = ["Month_1", "Month_2", "Month_3", "Month_4", "Month_5", "Month_6"]

df["Payment_Risk_Score"] = df[payment_cols].apply(
    lambda row: sum(1 for val in row if val in ["Late", "Missed"]), axis=1
)

df = pd.get_dummies(df, columns=["Employment_Status", "Credit_Card_Type", "Location"])
```

### 3. Train the Model

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

features = [col for col in df.columns if col not in ["Customer_ID", "Delinquent_Account"]]
X = df[features]
y = df["Delinquent_Account"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train_balanced, y_train_balanced)
```

### 4. Evaluate

```python
from sklearn.metrics import roc_auc_score, f1_score, classification_report

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

print(f"AUC-ROC : {roc_auc_score(y_test, y_prob):.3f}")
print(f"F1 Score: {f1_score(y_test, y_pred):.3f}")
print(classification_report(y_test, y_pred))
```

---

## Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data manipulation and cleaning |
| `numpy` | Numerical operations |
| `scikit-learn` | Random Forest, train/test split, metrics |
| `imbalanced-learn` | SMOTE for class imbalance |
| `shap` | Model explainability (post-deployment) |
| `openpyxl` | Reading `.xlsx` dataset files |
| `matplotlib` / `seaborn` | Visualisation (EDA plots) |

Install all dependencies:

```bash
pip install pandas numpy scikit-learn imbalanced-learn shap openpyxl matplotlib seaborn
```

---

## Glossary

| Term | Definition |
|---|---|
| **AUC-ROC** | Area Under the Receiver Operating Characteristic Curve — measures discrimination ability; 1.0 = perfect, 0.5 = random |
| **SMOTE** | Synthetic Minority Over-sampling Technique — generates synthetic minority-class examples to balance training data |
| **DTI** | Debt-to-Income Ratio — debt payments as a proportion of income; primary risk threshold is 0.40 |
| **SHAP** | SHapley Additive exPlanations — explains individual model predictions by attributing importance to each feature |
| **F1 Score** | Harmonic mean of Precision and Recall; preferred over accuracy for imbalanced classification |
| **Recall** | Proportion of actual delinquent customers correctly identified; prioritised in this project |
| **Feature Importance** | Random Forest output ranking which variables most influenced predictions |
| **Demographic Parity** | Fairness criterion: positive prediction rate should be equal across demographic groups |
| **Equal Opportunity** | Fairness criterion: recall (true positive rate) should be consistent across groups |
| **Class Imbalance** | Dataset condition where one outcome (84% non-delinquent) greatly outnumbers the other (16% delinquent) |

---

*Prepared by Tata iQ Analytics · For Geldium Internal Use Only · May 2025*

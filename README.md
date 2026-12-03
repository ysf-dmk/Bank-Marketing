# Bank Marketing — Machine Learning Project

## 1. Project Overview

This project is part of the Machine Learning course at ESILV
(A4 — Data Science & Artificial Intelligence, 2026–2027).

### Research Question

Can machine learning predict whether a customer will subscribe
to a bank term deposit before being contacted during a
marketing campaign?

### Business Objective

The objective is to help banks identify customers who are
more likely to subscribe to a term deposit, allowing them
to prioritize marketing contacts and allocate resources
more efficiently.

The project also investigates whether predictive models
remain reliable when evaluated on chronologically separated
data.

## 2. Team Members

| Member | Module | Responsibility |
|---|---|---|
| Chaima Garoui | Module 1 | EDA, data quality, error analysis and business interpretation |
| Youssef Damak | Module 2 | Data cleaning, preprocessing, feature engineering and split verification |
| Mariem Dridi | Module 3 | Baseline models, hyperparameter tuning and random/temporal evaluation |
| Adam Nasri | Module 4 | Alternative models, ensemble learning, interpretability and final model evaluation |

Detailed individual contributions are available in
`CONTRIBUTIONS.md`.

## 3. Dataset

The project uses the Bank Marketing dataset from the UCI
Machine Learning Repository.

Dataset source:
https://archive.ics.uci.edu/dataset/222/bank+marketing

| Characteristic | Value |
|---|---|
| Original dataset | bank-additional-full.csv |
| Cleaned dataset | bank_clean.csv |
| Original observations | 41,188 |
| Cleaned observations | 41,176 |
| Original predictors | 20 |
| Predictors after cleaning and feature engineering | 20 |
| Target variable | y |
| Target encoding | 0 = No, 1 = Yes |
| Machine learning task | Binary classification |
| Positive class proportion | Approximately 11.27% |
| Negative class proportion | Approximately 88.73% |

The dataset contains customer demographic information,
financial characteristics, previous marketing campaign
information and macroeconomic indicators.

The target distribution is imbalanced. Consequently,
accuracy alone is insufficient for evaluating model
performance.

## 4. Exploratory Data Analysis

The exploratory analysis investigated:

- Dataset structure and feature types.
- Numerical and categorical feature distributions.
- Missing values and implicit missing information.
- Duplicate observations.
- Target class imbalance.
- Subscription rates across demographic groups.
- Customer financial and campaign-related characteristics.
- Potential data leakage.
- Statistical reliability of subgroup estimates.

### Main Findings

| Data quality check | Result |
|---|---|
| Conventional missing values | 0 |
| Exact duplicate rows | 12 |
| Subscription rate | 11.27% |
| Non-subscription rate | 88.73% |
| Average customer age | 40.02 years |

Several categorical variables contain the value `unknown`,
representing implicit missing information.

Differences in subscription rates were observed across age,
occupation and education groups.

Wilson confidence intervals were used to assess the
statistical reliability of selected subgroup estimates.

These exploratory findings do not establish causal
relationships.

Detailed analysis is available in:

`EDA_and_Data_Quality.ipynb`

## 5. Data Cleaning and Preprocessing

A shared preprocessing module was developed to ensure
consistent experimental conditions across all models.

### Cleaning Decisions

- Removed 12 exact duplicate observations.
- Removed `duration` because it is only available after
  the marketing call and would introduce data leakage.
- Replaced the special value 999 in `pdays` with 0.
- Created the binary feature `was_contacted_before`.
- Preserved `unknown` as a separate categorical value.
- Encoded the target variable as 0 and 1.
- Preserved the original row order for temporal evaluation.

### Feature Preprocessing

- StandardScaler for numerical variables.
- OneHotEncoder for categorical variables.
- Passthrough for the binary contact-history indicator.
- Preprocessing fitted exclusively on training data.
- Preprocessing included inside model pipelines during
  cross-validation.

The fitted preprocessing pipeline produces 63 features
under the documented random training split.

After removing `duration`, some observations have identical
predictor values. These observations were retained and
documented as a methodological limitation.

Shared preprocessing functions are implemented in:

`src/data_prep.py`

Detailed verification is available in:

`Cleaning_Preprocessing.ipynb`

## 6. Experimental Design

Two evaluation protocols were used to investigate model
performance and temporal robustness.

### 6.1 Random Stratified Split

The dataset was divided using a stratified 60/20/20 split
with `random_state=42`.

| Dataset | Observations | Positive Class Rate |
|---|---:|---:|
| Training | 24,705 | 11.26% |
| Validation | 8,235 | 11.27% |
| Test | 8,236 | 11.27% |

StratifiedKFold with five folds was used for random-protocol
hyperparameter optimization.

### 6.2 Temporal Split

The dataset was divided sequentially using the original
row order, without shuffling.

| Dataset | Observations | Positive Class Rate |
|---|---:|---:|
| Training | 24,705 | 4.81% |
| Validation | 8,235 | 11.07% |
| Test | 8,236 | 30.83% |

TimeSeriesSplit with five folds was used for temporal
Logistic Regression hyperparameter optimization.

The temporal protocol assumes that the preserved dataset
row order represents chronological order.

### 6.3 Evaluation Rules

- Hyperparameters are selected using training
  cross-validation folds.
- Preprocessing is fitted independently within each
  cross-validation training fold.
- Decision thresholds are selected using validation data.
- Model selection is based on validation performance.
- Held-out test data is reserved for final evaluation.
- Random and temporal experiments use separate pipelines.

### 6.4 Evaluation Metrics

The following metrics are used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average Precision (AP)
- Confusion matrix

Average Precision is the primary hyperparameter selection
metric because of the imbalanced target distribution.

Average Precision summarizes precision-recall performance
and should be distinguished from trapezoidal integration
of the precision-recall curve.

## 7. Baseline Models

Two initial models were implemented:

- DummyClassifier using the prior strategy.
- Logistic Regression.

### Random-Split Validation Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Dummy Classifier | 0.8873 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1127 |
| Logistic Regression — Default | 0.9012 | 0.6926 | 0.2209 | 0.3350 | 0.8081 | 0.4742 |
| Logistic Regression — Optimized Threshold | 0.8884 | 0.5046 | 0.5269 | 0.5156 | 0.8081 | 0.4742 |

The optimized validation threshold was approximately 0.2385.

Threshold optimization substantially improved recall and
F1-score, although precision decreased.

This demonstrates the importance of selecting a decision
threshold that reflects the intended evaluation objective.

The F1-optimal threshold is not necessarily the most
economically appropriate threshold for a real campaign.

## 8. Logistic Regression Hyperparameter Tuning

GridSearchCV was used to optimize Logistic Regression under
both random and temporal evaluation protocols.

### Hyperparameter Search Space

| Hyperparameter | Candidate Values |
|---|---|
| C | 0.001, 0.01, 0.1, 1, 10, 100 |
| class_weight | None, balanced |
| solver | liblinear, lbfgs |
| Regularization | L2 |
| Maximum iterations | 2000 |

A total of 24 configurations were evaluated using
five-fold cross-validation for each protocol.

### Best Hyperparameters

| Parameter | Random Protocol | Temporal Protocol |
|---|---|---|
| C | 1.0 | 0.1 |
| class_weight | None | None |
| solver | liblinear | liblinear |
| Mean CV Average Precision | 0.4499 | 0.0557 |

### Tuned Model Validation Results

| Metric | Random — Tuned LR | Temporal — Tuned LR |
|---|---:|---:|
| Accuracy | 0.8880 | 0.3791 |
| Precision | 0.5031 | 0.1275 |
| Recall | 0.5269 | 0.7884 |
| F1-score | 0.5147 | 0.2195 |
| ROC-AUC | 0.8082 | 0.4841 |
| Average Precision | 0.4741 | 0.0985 |

Decision thresholds were independently optimized using
validation F1-score for each protocol.

Hyperparameter tuning provided negligible improvements
over the untuned Logistic Regression models.

Detailed baseline experiments, hyperparameter tuning,
confusion matrices and performance visualizations are
available in:

`Baseline_Model.ipynb`

## 9. Alternative Models and Ensemble Learning

Several alternative classifiers were implemented to
investigate whether more complex models improve predictive
performance.

### Individual Models

- Random Forest
- XGBoost
- LightGBM
- Calibrated Multi-Layer Perceptron (MLP)

RandomizedSearchCV with five-fold stratified
cross-validation and Average Precision scoring was used
to optimize the tree-based models.

The calibrated MLP was included as an out-of-course
approach to investigate neural networks and probability
calibration for tabular classification.

### Ensemble Models

Two heterogeneous ensemble approaches were implemented:

- Soft Voting Classifier
- Stacking Classifier with a Logistic Regression meta-learner

Both ensemble approaches combine the four tuned alternative
models.

### Random-Split Validation Comparison

| Model | Average Precision |
|---|---:|
| Dummy Classifier | 0.1127 |
| Logistic Regression — Untuned | 0.4742 |
| Logistic Regression — Tuned | 0.4741 |
| Calibrated MLP | 0.4798 |
| LightGBM | 0.4919 |
| XGBoost | 0.4920 |
| Soft Voting | 0.5006 |
| Random Forest | 0.5027 |
| Stacking | 0.5038 |

Stacking achieved the highest reported validation Average
Precision and was selected as the champion model.

Its improvement over tuned Random Forest was small,
indicating that additional model complexity should be
considered alongside predictive performance.

## 10. Final Model Evaluation

The selected Stacking model was evaluated on the random
held-out test set after model and threshold selection.

The selected validation threshold was approximately 0.2469.

### Champion Model — Validation Performance

| Metric | Stacking |
|---|---:|
| Average Precision | 0.5038 |
| ROC-AUC | 0.8231 |
| F1-score | 0.5362 |
| Precision | 0.4995 |
| Recall | 0.5787 |

### Final Random Holdout Test Results

| Metric | Logistic Regression Baseline | Stacking |
|---|---:|---:|
| Average Precision | 0.4423 | 0.4625 |
| ROC-AUC | 0.7908 | 0.7975 |
| F1-score | 0.4812 | 0.5086 |
| Recall | 0.5032 | 0.5593 |

Stacking identified 519 of the 928 actual subscribers
in the random test set.

The ensemble improved the reported test metrics compared
with the Logistic Regression baseline. However, the
improvements remain moderate.

These results describe performance under the random
evaluation protocol and do not establish reliability on
future campaigns.

Detailed alternative model and ensemble experiments are
available in:

`Alternative_Models_Comparison.ipynb`

## 11. Temporal Sensitivity Analysis

An additional temporal evaluation was conducted to assess
the robustness of the models when training and validation
observations are separated chronologically.

### Logistic Regression Comparison

All results below are based on validation data with
independently optimized decision thresholds.

| Model | Protocol | F1-score | ROC-AUC | AP |
|---|---|---:|---:|---:|
| Untuned LR | Random | 0.5156 | 0.8081 | 0.4742 |
| Tuned LR | Random | 0.5147 | 0.8082 | 0.4741 |
| Untuned LR | Temporal | 0.2187 | 0.4836 | 0.0984 |
| Tuned LR | Temporal | 0.2195 | 0.4841 | 0.0985 |

### Main Findings

- Temporal performance is substantially weaker than
  random-split performance.
- Logistic Regression hyperparameter tuning does not
  resolve the temporal generalization problem.
- Temporal ROC-AUC is close to or below 0.5.
- Temporal Average Precision is below the corresponding
  validation positive class proportion.
- Threshold optimization improves recall but does not
  improve ranking performance.
- The tuned temporal Logistic Regression model achieves
  78.84% recall but only 12.75% precision.

### Class Prevalence Shift

A substantial change in subscription rates was observed
across the temporal partitions:

| Partition | Subscription Rate |
|---|---:|
| Training | 4.81% |
| Validation | 11.07% |
| Test | 30.83% |

This finding indicates that the target distribution is
not stable over time.

Changes in macroeconomic conditions, customer behavior
and feature distributions may contribute to the observed
performance deterioration.

However, class prevalence shift alone does not establish
concept drift or identify its underlying causes.

The results demonstrate that random-split performance
should not be interpreted as sufficient evidence of
future campaign reliability.

## 12. Model Interpretability and Error Analysis

The project investigates model predictions and errors
to better understand predictive behavior and limitations.

### Interpretability

- Global feature importance analysis using SHAP.
- SHAP TreeExplainer applied to the tuned LightGBM model.
- Interpretation of influential predictive features.
- Validation error profiling for the Stacking model.

SHAP explanations describe model behavior and should not
be interpreted as evidence of causal relationships.

The LightGBM SHAP analysis does not directly explain
the complete Stacking ensemble.

### Error Analysis

The baseline error analysis includes:

- False positive and false negative analysis.
- Comparison of default and optimized decision thresholds.
- Subgroup recall and false positive rates.
- Statistical uncertainty using Wilson confidence intervals.
- Business cost sensitivity analysis.
- Cumulative gains and lift curves.
- Top-K customer targeting.

### Baseline Confusion Matrix Comparison

| Model | True Negatives | False Positives | False Negatives | True Positives |
|---|---:|---:|---:|---:|
| Default Logistic Regression | 7,216 | 91 | 723 | 205 |
| Optimized Logistic Regression | 6,827 | 480 | 439 | 489 |

Threshold optimization identified 284 additional
subscribers while generating 389 additional false
positives on the validation set.

This illustrates the trade-off between identifying
potential subscribers and avoiding unnecessary contacts.

## 13. Business-Oriented Evaluation

The project investigates how predicted subscription
probabilities could support marketing decisions.

### Customer Targeting

Customers are ranked according to their predicted
probability of subscribing.

The following results were obtained from the baseline
validation targeting analysis:

| Targeted Customers | Subscribers Captured | Lift |
|---|---:|---:|
| Top 5% | 28.23% | 5.64 |
| Top 10% | 46.88% | 4.68 |
| Top 20% | 65.19% | 3.26 |

Targeting the top 20% would reduce the number of contacts
from 8,235 to 1,647 in the validation simulation.

### Business Cost Analysis

Hypothetical false positive and false negative costs
were used to compare alternative decision thresholds.

The analysis demonstrates that the preferred threshold
depends on the relative costs of unnecessary contacts
and missed potential subscribers.

These costs are illustrative assumptions rather than
actual financial estimates.

The targeting results demonstrate potential value for
marketing resource allocation but do not establish actual
campaign profitability or causal impact.

Detailed error analysis, subgroup evaluation and business
simulations are available in:

`Model_Comparison_and_Error_Analysis.ipynb`

## 14. Methodological Limitations

The main limitations identified throughout the project are:

- Significant target class imbalance.
- Repeated predictor patterns after removing `duration`.
- Potential dependence between observations.
- Possible optimistic estimates under random splitting.
- Substantial temporal class prevalence shift.
- Potential changes in macroeconomic feature distributions.
- Weak temporal model generalization.
- Validation threshold selection optimism.
- Limited knowledge of actual business costs.
- Statistical uncertainty for small demographic subgroups.
- Limited evidence of probability calibration across
  different time periods.
- No evidence that observed associations are causal.
- Dependence of temporal evaluation on the preserved
  chronological ordering of the dataset.

The models should therefore be considered experimental
decision-support tools rather than production-ready
marketing systems.

## 15. AI Governance and Human Verification

AI tools were used as engineering assistants throughout
the project.

AI-generated recommendations and code were reviewed,
adapted, executed and verified by team members.

The governance documentation includes:

- Initial and constrained AI prompts.
- Dataset schema and methodological assumptions.
- Leakage prevention requirements.
- Statistical and technical verification procedures.
- Identification of AI-generated errors.
- Root cause analysis and corrective actions.
- Human decisions and individual accountability.

### Governance Files

| File | Purpose |
|---|---|
| PROMPT_LOG.md | Records AI interactions and prompt refinement |
| AI_AUDIT.md | Documents AI-generated issues, corrections and verification |
| CONTRIBUTIONS.md | Documents individual responsibilities and completed work |

AI-generated outputs were not treated as automatically
correct. Team members remain responsible for their
implementation, verification and interpretation.

## 16. Repository Structure

    Bank-Marketing/
    |
    |-- src/
    |   |-- data_prep.py
    |
    |-- bank-additional-full.csv
    |-- bank_clean.csv
    |
    |-- EDA_and_Data_Quality.ipynb
    |-- Cleaning_Preprocessing.ipynb
    |-- Baseline_Model.ipynb
    |-- Alternative_Models_Comparison.ipynb
    |-- Model_Comparison_and_Error_Analysis.ipynb
    |
    |-- PROMPT_LOG.md
    |-- AI_AUDIT.md
    |-- CONTRIBUTIONS.md
    |
    |-- requirements.txt
    |-- .gitignore
    |-- README.md

### Notebook Description

| Notebook | Description |
|---|---|
| EDA_and_Data_Quality.ipynb | Exploratory analysis and data quality assessment |
| Cleaning_Preprocessing.ipynb | Data cleaning, preprocessing and split verification |
| Baseline_Model.ipynb | Baseline models, threshold optimization, hyperparameter tuning and temporal evaluation |
| Alternative_Models_Comparison.ipynb | Alternative classifiers, ensemble learning, SHAP and final model evaluation |
| Model_Comparison_and_Error_Analysis.ipynb | Error analysis, subgroup performance and business evaluation |

## 17. Installation and Reproducibility

### Clone the Repository

    git clone https://github.com/ysf-dmk/Bank-Marketing.git
    cd Bank-Marketing

### Create a Virtual Environment

Python 3.11 was used for the baseline experiments.

On Windows:

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1

On Linux or macOS:

    python3.11 -m venv .venv
    source .venv/bin/activate

### Install Dependencies

    python -m pip install -r requirements.txt

### Launch Jupyter

Open the notebooks using VS Code with the Python and
Jupyter extensions, or use Jupyter Notebook if installed.

### Recommended Execution Order

1. EDA_and_Data_Quality.ipynb
2. Cleaning_Preprocessing.ipynb
3. Baseline_Model.ipynb
4. Alternative_Models_Comparison.ipynb
5. Model_Comparison_and_Error_Analysis.ipynb

Run the notebooks from the repository root to ensure
that relative dataset paths and shared module imports
are resolved correctly.

The final dependency list and complete notebook execution
should be verified in a clean environment before submission.

## 18. Project Progress

- [x] Problem definition
- [x] Dataset selection
- [x] Week 1 project specification
- [x] Exploratory data analysis
- [x] Data quality assessment
- [x] Data cleaning and preprocessing
- [x] Shared preprocessing module
- [x] Random and temporal evaluation protocols
- [x] Baseline implementation
- [x] Decision threshold optimization
- [x] Logistic Regression hyperparameter tuning
- [x] Alternative model experiments
- [x] Out-of-course calibrated MLP
- [x] Voting and Stacking ensembles
- [x] Validation model comparison
- [x] Random holdout test evaluation
- [x] SHAP feature attribution
- [x] Baseline error analysis
- [x] Subgroup performance analysis
- [x] Business cost sensitivity analysis
- [x] Gains, lift and Top-K targeting analysis
- [x] Individual AI governance contributions
- [ ] Final verification of macroeconomic drift analysis
- [ ] Extension of business and error analysis to the champion model
- [ ] Final AI governance review
- [ ] Final reproducibility verification
- [ ] Final report and figures
- [ ] Final presentation
- [ ] Final submission archive

## 19. Conclusion

This project demonstrates that machine learning can
identify customers with a higher likelihood of subscribing
to a bank term deposit under a random evaluation protocol.

Logistic Regression provides a competitive and interpretable
baseline. Threshold optimization substantially improves
its ability to identify potential subscribers.

More complex classifiers and ensemble methods provide
additional improvements, with Stacking achieving the
highest reported random validation Average Precision.

However, temporal evaluation reveals a substantial
generalization problem that is not resolved through
Logistic Regression hyperparameter tuning.

The observed class prevalence shift and potential changes
in feature distributions highlight the importance of
evaluating models under realistic temporal conditions.

Although the results demonstrate potential for more
efficient customer targeting, reliable deployment would
require further temporal validation, drift monitoring,
business-specific threshold selection and assessment of
actual campaign outcomes.

## 20. References

- Moro, S., Cortez, P., and Rita, P. (2014).
  A Data-Driven Approach to Predict the Success of Bank
  Telemarketing. Decision Support Systems, 62, 22–31.

- UCI Machine Learning Repository.
  Bank Marketing Dataset.
  https://archive.ics.uci.edu/dataset/222/bank+marketing

- Niculescu-Mizil, A., and Caruana, R. (2005).
  Predicting Good Probabilities with Supervised Learning.

- Gorishniy, Y., Rubachev, I., Khrulkov, V., and
  Babenko, A. (2021).
  Revisiting Deep Learning Models for Tabular Data.

- Lundberg, S. M., and Lee, S. I. (2017).
  A Unified Approach to Interpreting Model Predictions.

- Scikit-learn documentation.
  https://scikit-learn.org/stable/

- XGBoost documentation.
  https://xgboost.readthedocs.io/

- LightGBM documentation.
  https://lightgbm.readthedocs.io/

- SHAP documentation.
  https://shap.readthedocs.io/

---

Academic Project — ESILV — Machine Learning — 2026–2027
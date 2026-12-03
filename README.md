# Bank Marketing – Machine Learning Project

## Project Overview

This project is part of our Machine Learning course at ESILV (A4 – Data & AI, 2026–2027).

Our objective is to predict whether a customer will subscribe to a bank term deposit before being contacted during a marketing campaign.

The project explores how machine learning can help banks improve customer targeting and allocate marketing resources more efficiently.

## Team Members

| Member | Responsibility |
|---|---|
| Chaima Garoui | EDA, data quality, statistical analysis, model error analysis and business evaluation |
| Youssef Damak | Data cleaning, preprocessing, feature engineering and temporal split |
| Mariem Dridi | Baseline models, evaluation, hyperparameter tuning and threshold optimization |
| Adam Nasri | Alternative models, hyperparameter tuning, ensemble learning and final model evaluation |

## Dataset

We use the Bank Marketing dataset from the UCI Machine Learning Repository.

- Original file: `bank-additional-full.csv`
- Original observations: 41,188
- Observations after cleaning: 41,176
- Original input features: 20
- Target variable: `y` (yes/no)
- Machine learning task: Binary classification

Dataset source: https://archive.ics.uci.edu/dataset/222/bank+marketing

## 1. Exploratory Data Analysis

The exploratory analysis identified several important data quality and statistical issues.

| Data quality check | Result |
|---|---:|
| Standard missing values | 0 |
| Exact duplicate rows | 12 |
| Subscription rate | 11.27% |
| Non-subscription rate | 88.73% |
| Average customer age | 40.02 years |

Several categorical variables contain `unknown` values. The target distribution is imbalanced, making accuracy alone insufficient for model evaluation.

Subscription rates vary across age, occupation and education groups. Wilson confidence intervals were used to assess the reliability of estimates based on small customer groups.

## 2. Data Cleaning and Preprocessing

A shared preprocessing module was implemented in `src/data_prep.py`.

The main preprocessing decisions were:

- Remove 12 exact duplicate rows.
- Remove `duration` to prevent post-call data leakage.
- Handle the special value 999 in `pdays`.
- Create the binary feature `was_contacted_before`.
- Keep `unknown` as a separate categorical value.
- Encode categorical variables using OneHotEncoder.
- Scale numerical variables using StandardScaler.
- Encode the target as 0/1.
- Fit preprocessing transformations within training pipelines.

The shared stratified random split uses `random_state=42`.

| Dataset | Observations |
|---|---:|
| Training | 24,705 |
| Validation | 8,235 |
| Test | 8,236 |

An additional chronological split was implemented to investigate temporal generalization.

## 3. Baseline Models

The baseline experiments include:

- Dummy Classifier.
- Logistic Regression.
- Decision threshold optimization.
- Grid Search hyperparameter optimization.

Models are evaluated using accuracy, precision, recall, F1-score, ROC-AUC and Average Precision.

Initial Logistic Regression validation results:

| Metric | Result |
|---|---:|
| ROC-AUC | 0.8081 |
| Average Precision | 0.4742 |
| Default threshold F1-score | 0.3350 |
| Optimized threshold F1-score | 0.5156 |
| Default recall | 0.2209 |
| Optimized recall | 0.5269 |

Threshold optimization improves subscriber detection but increases the number of false positives.

## 4. Alternative Models and Ensemble Learning

The following models were implemented and compared:

- Random Forest.
- XGBoost.
- LightGBM.
- Calibrated Multi-Layer Perceptron.
- Soft Voting.
- Stacking.

Hyperparameter tuning was performed using stratified cross-validation.

Average Precision was used as the main model selection metric because of the imbalanced target distribution.

The calibrated MLP was included as an algorithm outside the scope of the course, supported by scientific references.

The latest documented ensemble experiments identify Stacking as the selected model based on validation Average Precision.

| Metric | Stacking validation |
|---|---:|
| Average Precision | 0.5038 |

The final model comparison and holdout results are documented in `Alternative_Models_Comparison.ipynb` and `ai-governance/AI_AUDIT.md`.

## 5. Error Analysis and Business Evaluation

Additional experiments were conducted on the Logistic Regression baseline using validation data.

### Classification errors

| Model | False positives | False negatives |
|---|---:|---:|
| Default Logistic Regression | 91 | 723 |
| Optimized Logistic Regression | 480 | 439 |

### Business cost sensitivity

Different hypothetical misclassification costs were investigated to understand the trade-off between missed subscribers and unnecessary customer contacts.

Break-even analysis showed that the preferred decision threshold depends on the relative costs of false positives and false negatives.

Actual bank campaign costs were unavailable, so these results represent illustrative scenarios rather than verified financial outcomes.

### Demographic error analysis

Model performance was analyzed across:

- Age groups.
- Occupations.
- Education levels.
- Marital status.

Recall and false positive rates were compared across customer groups. Wilson confidence intervals were used to account for statistical uncertainty.

Observed differences do not establish causal relationships or discrimination.

### Customer targeting

Customers were ranked according to their predicted subscription probabilities.

| Customers targeted | Subscribers captured | Lift |
|---|---:|---:|
| Top 5% | 28.23% | 5.64 |
| Top 10% | 46.88% | 4.68 |
| Top 20% | 65.19% | 3.26 |
| Top 30% | 73.81% | 2.46 |
| Top 50% | 83.62% | 1.67 |

These validation simulations illustrate the potential usefulness of probability-based customer targeting.

## 6. Temporal Sensitivity Analysis

A chronological split experiment was conducted to investigate whether the models generalize to later campaign periods.

Initial Logistic Regression validation results:

| Metric | Random split | Temporal split |
|---|---:|---:|
| Optimized F1-score | 0.5156 | 0.2187 |
| ROC-AUC | 0.8081 | 0.4836 |
| Average Precision | 0.4742 | 0.0984 |

The results reveal substantial deterioration in temporal generalization.

Changes in class distribution and macroeconomic conditions may contribute to this deterioration.

This experiment highlights the limitations of relying exclusively on random data splitting.

## 7. Repository Structure

| File | Description |
|---|---|
| `EDA_and_Data_Quality.ipynb` | Exploratory analysis and data quality |
| `Cleaning_Preprocessing.ipynb` | Data cleaning and preprocessing |
| `Baseline_Model.ipynb` | Baseline implementation and evaluation |
| `Alternative_Models_Comparison.ipynb` | Advanced models, tuning and ensembles |
| `Model_Comparison_and_Error_Analysis.ipynb` | Statistical error analysis and business evaluation |
| `src/data_prep.py` | Shared preprocessing functions |
| `bank-additional-full.csv` | Original dataset |
| `bank_clean.csv` | Cleaned dataset |
| `requirements.txt` | Python dependencies |
| `CONTRIBUTIONS.md` | Individual contributions |
| `ai-governance/PROMPT_LOG.md` | AI-assisted interactions |
| `ai-governance/AI_AUDIT.md` | AI limitations, corrections and experimental verification |

## 8. Reproducibility

Clone the repository:

```bash
git clone https://github.com/ysf-dmk/Bank-Marketing.git
cd Bank-Marketing
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Recommended notebook execution order:

1. EDA_and_Data_Quality.ipynb
2. Cleaning_Preprocessing.ipynb
3. Baseline_Model.ipynb
4. Alternative_Models_Comparison.ipynb
5. Model_Comparison_and_Error_Analysis.ipynb

Dependency completeness and full notebook execution are subject to final verification.

## 9. AI Governance

Generative AI tools were used to assist with code development, statistical analysis, debugging and documentation.

AI-assisted outputs were reviewed and experimentally verified where applicable.

The project documents AI interactions, methodological limitations, corrections and individual responsibilities in:

- `ai-governance/PROMPT_LOG.md`
- `ai-governance/AI_AUDIT.md`
- `CONTRIBUTIONS.md`

The AI governance files are organized in the `ai-governance/` directory, following the project submission requirements. Final verification of the documented AI interactions remains pending.
## 10. Limitations

- Imbalanced target distribution.
- Potential dependence between observations with identical feature vectors.
- Temporal and macroeconomic drift.
- Statistical uncertainty in small demographic groups.
- Lack of actual campaign cost information.
- Limited generalization to other banks and future campaigns.

## 11. Project Progress

- [x] Problem definition and dataset selection
- [x] Exploratory data analysis
- [x] Data cleaning and preprocessing
- [x] Baseline implementation
- [x] Hyperparameter optimization
- [x] Alternative model experiments
- [x] Ensemble learning
- [x] Statistical error analysis
- [x] Business targeting analysis
- [x] Temporal sensitivity analysis
- [ ] Final reproducibility verification
- [ ] Final governance review
- [ ] Final report and presentation

## References

- Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306
- Gorishniy et al. (2021). Revisiting Deep Learning Models for Tabular Data.
- Niculescu-Mizil and Caruana (2005). Predicting Good Probabilities with Supervised Learning.
Academic Project — ESILV — Machine Learning — 2026–2027

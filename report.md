# Predicting Online Shopping Purchase Intention Using Supervised Classification

**Dataset Title:** Online Shoppers Purchasing Intention Dataset (UCI Machine Learning Repository / Kaggle)  
**Course:** AID 311 — Mathematics of Data Science  
**Section:** AID2  

**Submitted by:**  
- Salma Medhat Ismail Hammouda — ID: 320240082  
- Malak Mohamed Fawzy — ID: 320240101  

---

## 2. Brief Summary

In this project, we investigate which visitor browsing behaviors and session attributes predict online purchase completion (`Revenue`) using the Online Shoppers Purchasing Intention dataset (12,330 raw sessions, 18 columns; 12,205 sessions after removing 125 exact duplicates). Because only 15.63% of deduplicated sessions result in a purchase, accuracy alone is misleading, so we evaluate models using F1-score, precision, recall, and ROC-AUC. After a stratified 80/20 split (9,764 training and 2,441 test sessions), we train leak-free preprocessing pipelines combining `StandardScaler` and `OneHotEncoder` with a majority-class `DummyClassifier` baseline, Logistic Regression, Decision Tree, KNN (`k=5`), and Random Forest. We handle class imbalance with balanced class weights and tune hyperparameters via 5-fold stratified cross-validation, alongside Chi-square and Mann-Whitney U tests, feature reduction, threshold analysis, PCA (numeric-only and full encoded features for both Random Forest and Logistic Regression), and an ablation removing `PageValues`. Our Tuned Random Forest generalizes best, achieving test F1 = 0.6794, ROC-AUC = 0.9340, recall = 0.7932, and precision = 0.5941 with a controlled train-test F1 gap (0.0860 vs. 0.3222 before tuning). While `PageValues` dominates predictions, removing it still leaves ROC-AUC = 0.7836 driven by `ProductRelated_Duration`, `ExitRates`, and `Month`.

---

## 3. Research Question and Motivation

**Research Question:** Which visitor navigation behaviors, page-engagement metrics, and session context attributes predict whether an online shopping session ends in a purchase (`Revenue = True`)?

**Motivation and Dataset Suitability:** E-commerce websites log detailed clickstream session attributes, yet most visits end without a transaction (84.37% non-purchases in the cleaned data). Predicting conversion intent from session behavior helps identify high-intent visits and understand which navigation signals distinguish buyers from casual browsers. This dataset suits our question because every record captures a complete session across three complementary dimensions: page-type counts and durations, aggregate engagement metrics (`BounceRates`, `ExitRates`, `PageValues`), and session context (`Month`, `SpecialDay`, `VisitorType`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`).

**Task, Source, and Structure:**
- **Prediction Task:** Binary supervised classification.
- **Dataset Source:** UCI Machine Learning Repository (ID 468) and Kaggle (`henrysue/online-shoppers-intention`), introduced by Sakar et al. (2019).
- **Records and Features:** 12,330 raw records and 18 columns (17 predictors and 1 target); 12,205 records remain after removing 125 exact duplicates (1.01%).
- **Target Variable (`Revenue`):** Boolean indicator (`False` = no purchase, `True` = purchase), with 10,422 (84.53%) negative and 1,908 (15.47%) positive cases in the raw dataset, and 10,297 (84.37%) negative vs. 1,908 (15.63%) positive cases after deduplication.
- **Predictors (17 total):**
  - *Continuous Numeric (10):* `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration`, `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay`.
  - *Categorical / Coded Nominal (7):* `Month`, `VisitorType`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`.

---

## 4. Dataset and Methods

### 4a. Data Inspection and Cleaning

Before modifying any records, we audited column types, missingness, duplicates, value ranges, negative entries, IQR outliers, and rare categories:

- **Missing and Negative Values (No Issue):** Every column had 0 missing values, and no numeric feature contained negative values. Consequently, no row-dropping or complex imputation was required in practice, though we retained median/mode `SimpleImputer` steps inside our preprocessing pipeline for deployment safety.
- **Duplicate Rows:** We identified 125 exact duplicate rows (1.01% of 12,330). Removing them reduced the dataset to 12,205 sessions (10,297 `False`, 1,908 `True`). We dropped exact duplicates because repeated identical sessions across train and validation splits can leak patterns and artificially inflate cross-validation scores.
- **Value Ranges and Skewed Outliers:** Numeric engagement metrics were heavily right-skewed and zero-inflated (for example, `ProductRelated_Duration` ranged from 0.0 to 63,973.52, and IQR outlier flags reached 22.14% for `PageValues` and 21.34% for `Informational`). Because these extreme values represent genuine long browsing sessions rather than recording errors, we did not clip or delete them; instead, we used Spearman correlation alongside Pearson correlation and included tree-based models alongside scaled linear/distance models.
- **Coded Nominal Categories and Rare Levels:** Four integer columns (`OperatingSystems`, `Browser`, `Region`, `TrafficType`) encode nominal categories rather than ordered quantities. We cast them (along with `Weekend`) to strings prior to one-hot encoding so linear and distance models would not treat numeric IDs as continuous magnitudes. Rare categories (<1% of sessions) appeared in `VisitorType` (`Other`: 0.69% raw / 0.66% clean), `OperatingSystems` (5, 6, 7, 8), `Browser` (3, 7, 9, 11, 12, 13), and `TrafficType` (7, 9, 12, 14–19). For predictive modeling, we retained these levels and used `OneHotEncoder(handle_unknown='ignore')` so unseen fold categories map safely to zero vectors without leakage; for Chi-square hypothesis testing, we merged categories below 2% so expected cell count assumptions hold.

### 4b. Descriptive Statistics and Exploratory Data Analysis

**Table 1** summarizes the 10 continuous numeric features across the 12,205 deduplicated sessions (`tables/01_numeric_descriptive_stats.csv`).

| Feature | Count | Mean | Std | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| `Administrative` | 12205 | 2.3389 | 3.3304 | 0.0 | 1.0000 | 27.0 |
| `Administrative_Duration` | 12205 | 81.6463 | 177.4918 | 0.0 | 9.0000 | 3398.75 |
| `Informational` | 12205 | 0.5087 | 1.2756 | 0.0 | 0.0000 | 24.0 |
| `Informational_Duration` | 12205 | 34.8255 | 141.4248 | 0.0 | 0.0000 | 2549.38 |
| `ProductRelated` | 12205 | 32.0456 | 44.5936 | 0.0 | 18.0000 | 705.0 |
| `ProductRelated_Duration` | 12205 | 1206.9825 | 1919.6014 | 0.0 | 608.9429 | 63973.52 |
| `BounceRates` | 12205 | 0.0204 | 0.0453 | 0.0 | 0.0029 | 0.2 |
| `ExitRates` | 12205 | 0.0415 | 0.0462 | 0.0 | 0.0250 | 0.2 |
| `PageValues` | 12205 | 5.9496 | 18.6537 | 0.0 | 0.0000 | 361.76 |
| `SpecialDay` | 12205 | 0.0619 | 0.1997 | 0.0 | 0.0000 | 1.0 |

*Table 1: Descriptive statistics for continuous numeric predictors after deduplication (N = 12,205).*

For every numeric feature, the standard deviation exceeds the mean and the median lies well below the mean, confirming strong positive skewness. For instance, `PageValues` has a median of 0.0 but a mean of 5.95 (max = 361.76), indicating that most sessions visit only zero-value pages while high-value visits occur in the upper tail. Categorical frequencies (summarized in **Table 2**, with full breakdowns in Appendix **Table A1**) show that traffic concentrates in May (27.28%) and Nov (24.43%), among `Returning_Visitor` (85.46%) vs. `New_Visitor` (13.87%), and on weekdays (76.58%) vs. weekends (23.42%).

| Variable | Top Categories (% of Sessions) |
|---|---|
| `Revenue` (Target) | `False`: 10,297 (84.37%), `True`: 1,908 (15.63%) |
| `Month` | May (27.28%), Nov (24.43%), Mar (15.24%), Dec (13.98%), Oct (4.50%) |
| `VisitorType` | `Returning_Visitor` (85.46%), `New_Visitor` (13.87%), `Other` (0.66%) |
| `Weekend` | `False` (76.58%), `True` (23.42%) |
| `OperatingSystems` / `Browser` / `Region` / `TrafficType` | Dominant codes: OS 2 (53.59%), Browser 2 (64.59%), Region 1 (38.62%), TrafficType 2 (32.04%) |

*Table 2: Summary of key categorical feature frequencies (N = 12,205; complete table in Appendix Table A1).*

![Figure 1: Target class distribution and purchase conversion rates by Month, VisitorType, and Weekend.](figures/01_eda_target_and_categoricals.png)
*Figure 1: Target distribution (`Revenue`) and conversion rates across `Month`, `VisitorType`, and `Weekend`.*

**Figure 1** highlights the 84.4% vs. 15.6% class imbalance alongside clear seasonal and behavioral differences in conversion rate. Purchase rates peak in Nov (25.49%) and Oct (20.95%) compared with Feb (1.66%) and May (10.96%), while `New_Visitor` sessions convert at 24.93% versus 14.09% for `Returning_Visitor` sessions (`Weekend`: 17.45% vs. 15.08% on weekdays). These shifts indicate that calendar timing and visitor novelty carry predictive signal for purchase intention.

![Figure 2: Boxplots comparing key numeric session metrics between non-purchasing and purchasing sessions.](figures/02_eda_numeric_boxplots.png)
*Figure 2: Distributions of key numeric metrics by `Revenue` (`log1p` scale applied to right-skewed count/duration/value variables).*

**Figure 2** shows stark separation between buyers and non-buyers on `PageValues`, `ExitRates`, `BounceRates`, and `ProductRelated` browsing depth. Purchasing sessions record markedly higher `PageValues` and `ProductRelated` counts/durations while exhibiting noticeably lower `BounceRates` and `ExitRates`. Visually, `PageValues` provides the cleanest separation between the two classes.

### 4c. Mathematical and Statistical Analysis

To quantify bivariate relationships, we computed both **Pearson linear correlation** (r) and **Spearman rank correlation** (rho), as well as grouped means and medians split by `Revenue` (**Table 3**, **Figure 3**, and **Figure 4**). Using Spearman alongside Pearson is mathematically motivated by the extreme skew and zero-inflation seen in **Table 1**: Pearson measures strictly linear association and is sensitive to upper-tail outliers, whereas Spearman operates on ranks and captures monotonic association robustly.

| Feature | Pearson r (`Revenue`) | Spearman rho (`Revenue`) | Mean (`False`) | Mean (`True`) | Median (`False`) | Median (`True`) |
|---|---:|---:|---:|---:|---:|---:|
| `PageValues` | 0.4919 | 0.6257 | 2.0000 | 27.2645 | 0.0000 | 16.7581 |
| `ExitRates` | -0.2043 | -0.2510 | 0.0455 | 0.0196 | 0.0284 | 0.0160 |
| `ProductRelated_Duration` | 0.1501 | 0.2127 | 1082.9769 | 1876.2096 | 526.0000 | 1109.9062 |
| `ProductRelated` | 0.1560 | 0.1943 | 29.0504 | 48.2102 | 16.0000 | 29.0000 |
| `Administrative` | 0.1363 | 0.1645 | 2.1434 | 3.3936 | 1.0000 | 2.0000 |
| `Administrative_Duration` | 0.0918 | 0.1605 | 74.6353 | 119.4832 | 0.0000 | 52.3667 |
| `BounceRates` | -0.1451 | -0.1436 | 0.0232 | 0.0051 | 0.0039 | 0.0000 |
| `Informational` | 0.0936 | 0.1119 | 0.4573 | 0.7862 | 0.0000 | 0.0000 |
| `Informational_Duration` | 0.0694 | 0.1102 | 30.6033 | 57.6114 | 0.0000 | 0.0000 |
| `SpecialDay` | -0.0836 | -0.0883 | 0.0691 | 0.0232 | 0.0000 | 0.0000 |

*Table 3: Pearson and Spearman correlations with `Revenue` and grouped means/medians (`tables/03_numeric_correlations_with_revenue.csv`).*

![Figure 3: Pearson correlation heatmap across continuous numeric variables and binary Revenue.](figures/03_eda_pearson_heatmap.png)
*Figure 3: Pearson linear correlation heatmap for continuous numeric predictors and `Revenue`.*

![Figure 4: Spearman rank correlation heatmap across continuous numeric variables and binary Revenue.](figures/10_spearman_correlation_heatmap.png)
*Figure 4: Spearman rank correlation heatmap for continuous numeric predictors and `Revenue`.*

Across both correlation measures (**Table 3**, **Figures 3–4**), `PageValues` exhibits the strongest positive relationship with `Revenue` (Pearson r = 0.4919, Spearman rho = 0.6257; mean 27.26 for buyers vs. 2.00 for non-buyers), while `ExitRates` shows the strongest negative correlation (r = -0.2043, rho = -0.2510). **Figures 3 and 4** also reveal strong predictor collinearity between `BounceRates` and `ExitRates` (Pearson r = 0.9021, Spearman rho = 0.5894) and between page counts and durations (`ProductRelated` vs. `ProductRelated_Duration`: Pearson r = 0.8603, Spearman rho = 0.8792; `Administrative` pair: Spearman rho = 0.9393; `Informational` pair: Spearman rho = 0.9508).

**Limitations of Correlation Here:** Neither Pearson nor Spearman correlation is suitable for the nominal coded predictors (`Month`, `VisitorType`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`) because integer IDs like `Browser = 2` vs. `Browser = 10` carry no ordinal or interval meaning. For those variables, contingency tables and Chi-square tests are required instead.

### 4d. Features and Preprocessing

- **Predictor Selection Decision (Based Strictly on Training/CV Evidence):** Using only `X_train` and `y_train` to prevent test leakage, we checked for redundant or non-informative predictors: `BounceRates` is strongly collinear with `ExitRates` on the training set (Pearson r = 0.9000), while `Region` shows no statistically significant association with `Revenue` on `X_train` (Chi-square = 6.6469, dof = 8, p = 0.5752) and negligible cross-validation permutation importance inside `X_train` (F1 drop = 0.0016). We evaluated a reduced 15-feature pipeline dropping `BounceRates` and `Region` against the full 17-feature pipeline (**Table 5**). Because the 15-feature model matched the 17-feature model within 0.0002 CV F1 (0.6743 vs. 0.6745; test ROC-AUC 0.9348 vs. 0.9340), **we explicitly retain all 17 features in our main pipeline** for schema consistency across all baseline, PCA, and tuned comparisons (Random Forest naturally handles collinearity via random feature subsampling at `max_features=0.5`), while demonstrating that `BounceRates` and `Region` can be safely omitted if a simpler 15-feature model is preferred.
- **Encoding and Scaling Justification:** Categorical predictors (`Month`, `VisitorType`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType`) were encoded with `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`, expanding the 17 raw columns into 74 encoded features without imposing false ordinal order on nominal codes. Numeric predictors were standardized using `StandardScaler` (`(x - mu) / sigma`), which is essential for `LogisticRegression` (whose L2 penalty and L-BFGS optimization depend on uniform feature scale), `KNeighborsClassifier` (whose Euclidean distances would otherwise be dominated by `ProductRelated_Duration` reaching 63,973 while `ExitRates` stays below 0.2), and `PCA` (which maximizes variance and would otherwise align components with unscaled high-magnitude durations). Tree models are scale-invariant, so scaling does not harm them.
- **Preventing Data Leakage:** We placed all imputation, scaling, and encoding inside an unfitted `ColumnTransformer` wrapped in a scikit-learn `Pipeline`. Every transformer (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) was fit **strictly on `X_train`** (or inside each training fold during 5-fold cross-validation) and only `.transform()` was called on validation or held-out test folds.

### 4e. Modeling Setup

- **Train/Test Split:** We used a stratified 80/20 split (`random_state=42`), producing 9,764 training sessions and 2,441 test sessions, each preserving the exact 15.63% positive `Revenue` proportion. Stratification prevents variance in the rare positive-class ratio between splits. A time-ordered split was not used because session records lack exact timestamps beyond month labels and the dataset was sampled across unique users over one year.
- **Baseline and Candidate Models:** We compared a majority-class `DummyClassifier(strategy='most_frequent')` baseline against four diverse classifiers spanning the bias-variance spectrum:
  1. **Logistic Regression (`max_iter=1000`):** High-bias, low-variance linear decision boundary in log-odds space; interpretable and fast.
  2. **Decision Tree:** Low-bias, high-variance non-linear partitioner capable of capturing interaction rules (e.g., `PageValues` thresholds by `Month`) but prone to overfitting when unpruned.
  3. **KNN (`k=5`):** Non-parametric local distance classifier sensitive to feature scaling and high dimensionality (74 one-hot features).
  4. **Random Forest (`n_estimators=200`):** Bagged ensemble of randomized trees that reduces the variance of single decision trees while capturing non-linear interactions across skewed and categorical predictors.
- **Evaluation Metrics and Why Accuracy Misleads:** We evaluated models on the test set using confusion matrices, accuracy, precision, recall, F1-score, ROC-AUC, and PR-AUC (Average Precision). With 84.37% non-buyers, accuracy alone is misleading: the `DummyClassifier` achieves 84.35% test accuracy simply by predicting `False` for every session while achieving 0.0000 recall and 0.0000 F1 on actual purchasers. F1-score (harmonic mean of precision and recall on the positive class) and ROC-AUC / PR-AUC therefore provide meaningful measures of conversion detection.

### 4f. Optional Extensions (Included and Skipped)

We included nine targeted extensions that directly address characteristics of this dataset:
1. **Hypothesis Testing (Chi-square with Rare-Level Grouping & Mann-Whitney U):** Formally tests whether observed categorical and `PageValues` differences hold statistically (`H0` vs. `H1`), while explicitly checking minimum expected cell counts (>= 5) and merging rare categories (<2%) so Chi-square assumptions hold.
2. **5-Fold Stratified Cross-Validation (mean ± std):** Measures fold-to-fold stability on the training set before touching the test set.
3. **ROC-AUC and Precision-Recall Curves:** Compare ranking quality across thresholds (`ROC-AUC`) and minority-class precision tradeoffs (`PR-AUC`).
4. **Learning Curve:** Diagnoses whether our tuned model suffers from bias, variance, or insufficient sample size as training data grows from 15% to 100%.
5. **Out-of-Fold Threshold Analysis:** Uses 5-fold CV probabilities on `X_train` to evaluate probability cutoffs without leaking `X_test`.
6. **Class Weighting (`class_weight='balanced'` / `'balanced_subsample'`):** Penalizes missed minority purchases proportionally to inverse class frequency.
7. **Hyperparameter Tuning (`RandomizedSearchCV` / `GridSearchCV`):** Regularizes tree depth and leaf size to reduce the baseline Random Forest overfitting gap while optimizing CV F1.
8. **PCA (Full Encoded & Numeric-Only for Both RF and Logistic Regression):** Tests whether orthogonal variance compression helps either a tree model (applying PCA to all 74 features or only the 10 numeric features) or a linear model (`LogisticRegression`).
9. **Behavioral Ablation Without `PageValues`:** Measures how well pure navigation and session context predict purchases when `PageValues` is removed, exposing secondary behavioral drivers and quantifying sensitivity to `PageValues`.

**Skipped Optional Extensions:** We deliberately omitted **Kernel PCA** (high O(n^2)–O(n^3) memory/runtime cost on 9,764 rows with poor interpretability when Random Forest already models non-linearities), **wrapper feature selection** such as RFE (expensive across 74 one-hot columns and prone to selection overfitting compared with training/CV permutation checks), and **learning-rate experiments** (relevant to gradient boosting or neural networks trained via step-size optimization; `xgboost` was not installed in our Python environment, and Random Forest / L-BFGS Logistic Regression do not use a step-size learning rate).

---

## 5. Results

### 5a. Hypothesis Testing, Assumption Checks, and Feature Reduction

**Table 4** reports the formal hypothesis tests for `VisitorType` vs. `Revenue` and `PageValues` by `Revenue`, along with assumption checks and grouped Chi-square tests across all seven categorical columns (`tables/10_chi2_assumptions_grouped.csv`).

| Test / Variable | Null Hypothesis (`H0`) / Grouping | Raw Min Expected | Assumption Check | Statistic & p-value | Interpretation |
|---|---|---:|---|---|---|
| Chi-square (`VisitorType` vs. `Revenue`) | Independent | 12.66 | PASS (>= 5) | chi2 = 130.6676, dof = 2, p = 4.23e-29 | Reject `H0`; conversion differs across visitor types. |
| Chi-square (`Month` vs. `Revenue`) | Independent | 28.30 | PASS (>= 5) | chi2 = 376.2798, dof = 9, p = 1.57e-75 | Reject `H0`; strong seasonal effect. |
| Chi-square (`Weekend` vs. `Revenue`) | Independent | 446.95 | PASS (>= 5) | chi2 = 9.2048, dof = 1, p = 0.0024 | Reject `H0`; weekend sessions convert slightly higher. |
| Chi-square (`Region` vs. `Revenue`) | Independent | 49.71 | PASS (>= 5) | chi2 = 9.6794, dof = 8, p = 0.2883 | Fail to reject `H0`; region shows no significant association. |
| Chi-square (`OperatingSystems`, grouped <2%) | Independent (merged 4 rare codes) | 0.94 (raw FAIL) | Grouped min = 16.73 (PASS) | chi2 = 73.1601, dof = 4, p = 4.88e-15 | Reject `H0`; OS groups remain associated with `Revenue`. |
| Chi-square (`TrafficType`, grouped <2%) | Independent (merged 9 rare codes) | 0.16 (raw FAIL) | Grouped min = 38.61 (PASS) | chi2 = 329.8109, dof = 10, p = 7.62e-65 | Reject `H0`; traffic source strongly relates to `Revenue`. |
| Chi-square (`Browser`, grouped <2%) | Independent (merged 9 rare codes) | 0.16 (raw FAIL) | Grouped min = 72.69 (PASS) | chi2 = 6.4860, dof = 4, p = 0.1657 | Fail to reject `H0` once tiny cells are merged! |
| Mann-Whitney U (`PageValues` by `Revenue`) | Identical distributions | N/A | Shapiro-Wilk buyers: p = 3.79e-30 (non-normal) | U = 16,951,382.0, p < 1e-16 (median 16.76 vs. 0.00) | Reject `H0`; buyers have far higher `PageValues`. |

*Table 4: Formal hypothesis tests and Chi-square expected-count checks (`N = 12,205`; `tables/10_chi2_assumptions_grouped.csv`).*

Notably, checking expected cell counts revealed an important caution: in raw form, `Browser` yielded an apparent significant p-value (0.0038) solely because tiny categories (some with only 1 session) gave a minimum expected count of 0.16. Once rare categories (<2%) were merged into `Other_Rare` (minimum expected count = 72.69), `Browser` was no longer statistically significant (p = 0.1657). By contrast, `OperatingSystems` and `TrafficType` remained strongly significant after grouping.

**Table 5** summarizes the feature reduction check motivated by `X_train` collinearity and Chi-square evidence.

| Feature Set | 5-Fold CV F1 | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|
| Full (17 features — retained in unified pipeline) | 0.6745 | 0.6794 | 0.9340 |
| Reduced (dropped `BounceRates`, `Region` -> 15 features) | 0.6743 | 0.6771 | 0.9348 |

*Table 5: Feature reduction comparison (`tables/05_feature_reduction_comparison.csv`).*

### 5b. Baseline Models, Imbalance Handling, Tuning, and Test Evaluation

**Figure 5** and **Figure 6** summarize 5-fold cross-validation performance before and after applying `class_weight='balanced'`. In **Figure 5**, the default `Random Forest` leads baseline CV (ROC-AUC = 0.9225, F1 = 0.6187), well above `DummyClassifier` (F1 = 0.0000, ROC-AUC = 0.5000), while baseline `Logistic Regression` (recall = 0.3722) and `KNN` (recall = 0.3794) miss over 60% of buyers because default decision boundaries favor the 84.4% majority class. In **Figure 6**, adding `class_weight='balanced'` lifts `Random Forest` CV recall from 0.5164 to 0.7182 (F1: 0.6187 to 0.6784) and `Logistic Regression` CV recall from 0.3722 to 0.7536 (F1: 0.4956 to 0.6066).

![Figure 5: 5-fold stratified CV performance across baseline models.](figures/04_baseline_cv_comparison.png)
*Figure 5: Baseline models evaluated with 5-fold stratified cross-validation.*

![Figure 6: Comparison of recall and F1 before and after class_weight='balanced' handling.](figures/05_imbalance_cv_comparison.png)
*Figure 6: Effect of `class_weight='balanced'` on 5-fold CV recall and F1-score.*

**Table 6** reports 5-fold CV (mean ± std), training F1, held-out test metrics, and train-test F1 gaps across all 9 core models, and **Figure 7** shows their test-set confusion matrices.

| Model | CV F1 (mean ± std) | CV AUC (mean ± std) | Train F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | Train-Test F1 Gap |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tuned Random Forest** | **0.6745 ± 0.0124** | **0.9327 ± 0.0043** | **0.7654** | **0.8828** | **0.5941** | **0.7932** | **0.6794** | **0.9340** | **0.0860** |
| Random Forest (balanced) | 0.6784 ± 0.0210 | 0.9269 ± 0.0043 | 0.9987 | 0.8923 | 0.6381 | 0.7199 | 0.6765 | 0.9255 | 0.3222 |
| Random Forest (baseline) | 0.6187 ± 0.0165 | 0.9225 ± 0.0042 | 1.0000 | 0.9033 | 0.7684 | 0.5471 | 0.6391 | 0.9239 | 0.3609 |
| Tuned Logistic Regression | 0.6199 ± 0.0240 | 0.8985 ± 0.0108 | 0.6268 | 0.8587 | 0.5325 | 0.7932 | 0.6372 | 0.9099 | -0.0105 |
| Logistic Regression (balanced) | 0.6066 ± 0.0240 | 0.8991 ± 0.0119 | 0.6155 | 0.8460 | 0.5050 | 0.7958 | 0.6179 | 0.9097 | -0.0024 |
| Decision Tree (baseline) | 0.5673 ± 0.0180 | 0.7463 ± 0.0086 | 1.0000 | 0.8632 | 0.5571 | 0.6126 | 0.5835 | 0.7611 | 0.4165 |
| Logistic Regression (baseline) | 0.4956 ± 0.0282 | 0.8885 ± 0.0122 | 0.4998 | 0.8869 | 0.7524 | 0.4136 | 0.5338 | 0.8996 | -0.0340 |
| KNN (`k=5`) | 0.4788 ± 0.0219 | 0.7766 ± 0.0155 | 0.5983 | 0.8734 | 0.6622 | 0.3901 | 0.4909 | 0.7958 | 0.1074 |
| Dummy (Majority) | 0.0000 ± 0.0000 | 0.5000 ± 0.0000 | 0.0000 | 0.8435 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |

*Table 6: Cross-validation (5-fold stratified) and held-out test-set comparison across all 9 core models (`tables/06_all_models_test_and_cv_comparison.csv`).*

![Figure 7: Held-out test confusion matrices across all 9 models.](figures/11_all_models_confusion_matrices.png)
*Figure 7: Test-set confusion matrices (N = 2,441) for baseline, balanced, and tuned models.*

**Table 6** and **Figure 7** show why accuracy alone is deceptive: `Random Forest (baseline)` obtains the highest raw test accuracy (0.9033) only by missing 45.29% of buyers (recall = 0.5471). Comparing `Tuned Random Forest` (`n_estimators=350`, `max_depth=16`, `min_samples_split=5`, `min_samples_leaf=10`, `max_features=0.5`, `class_weight='balanced_subsample'`) against `Random Forest (balanced)` shows that their test F1 scores (0.6794 vs. 0.6765) are within CV noise, and `Random Forest (balanced)` even edges ahead slightly in mean CV F1 (0.6784 vs. 0.6745). The decisive advantage of `Tuned Random Forest` is generalization control: regularizing depth and leaf size slashes the train-test F1 gap from 0.3222 (and 0.3609 baseline) down to 0.0860, lowers CV fold standard deviation (0.0124 vs. 0.0210), and achieves higher test ROC-AUC (0.9340 vs. 0.9255) and recall (0.7932 vs. 0.7199). For `Logistic Regression`, tuning `C=0.01` with `class_weight='balanced'` lifts test F1 from 0.5338 (baseline) and 0.6179 (unregularized balanced) to 0.6372 (`tables/07_tuning_before_after_test.csv`) with virtually zero overfitting (gap = -0.0105).

### 5c. ROC, Precision-Recall, Threshold, Learning Curve, PCA, and No-`PageValues` Ablation

![Figure 8: Test-set confusion matrix, ROC curve, and Precision-Recall curve for Tuned Random Forest.](figures/08_best_model_test_evaluation.png)
*Figure 8: Held-out test evaluation of `Tuned Random Forest` (ROC-AUC = 0.9340, AP = 0.7516).*

![Figure 9: Overlaid test-set ROC curves across key representative models.](figures/13_all_models_roc_curves.png)
*Figure 9: ROC curve comparison across 6 representative models on the held-out test set.*

**Figures 8 and 9** confirm that `Tuned Random Forest` (ROC-AUC = 0.9340, Average Precision AP = 0.7516, nearly 5x the 0.156 random PR baseline) dominates linear (0.910), KNN (0.796), and single-tree (0.761) models across operating thresholds. In **Figure 10**, sweeping decision thresholds on 5-fold out-of-fold CV probabilities identifies 0.60 as the CV-optimal F1 cutoff: moving from the default 0.50 threshold to 0.60 raises test precision from 0.5941 to 0.6393 and nudges test F1 to 0.6829, while reducing recall from 0.7932 to 0.7330.

![Figure 10: Out-of-fold precision, recall, and F1 across decision thresholds for Tuned Random Forest.](figures/14_threshold_analysis.png)
*Figure 10: Precision, recall, and F1 vs. probability threshold (`Tuned Random Forest`, 5-fold OOF CV).*

![Figure 11: Learning curve for Tuned Random Forest across training set sizes.](figures/12_best_model_learning_curve.png)
*Figure 11: Learning curve for `Tuned Random Forest` showing training vs. 5-fold CV F1.*

In **Figure 11**, the training F1 curve rises toward 0.76 while the 5-fold CV F1 curve remains nearly flat between roughly 0.665 and 0.675 as training size grows from 1,171 to 7,811 sessions per fold. That flat validation trajectory indicates that adding more rows alone would yield minimal improvement under the current feature set.

![Figure 12: Cumulative explained variance of PCA components fitted on X_train only.](figures/15_pca_explained_variance.png)
*Figure 12: PCA cumulative explained variance across the 74 encoded features (`X_train` only).*

| Model & Feature Representation | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Tuned RF — Original (74 encoded features) | 0.8828 | 0.5941 | 0.7932 | 0.6794 | 0.9340 |
| Tuned RF — Numeric-only PCA (8/10 nums, 97.8% var) + OHE | 0.8783 | 0.5884 | 0.7408 | 0.6559 | 0.9144 |
| Tuned RF — Full PCA 95% (28/74 comps, 95.42% var) | 0.8857 | 0.6132 | 0.7304 | 0.6667 | 0.9182 |
| Tuned LR — Original (74 encoded features) | 0.8587 | 0.5325 | 0.7932 | 0.6372 | 0.9099 |
| Tuned LR — Full PCA 95% (28/74 comps, 95.42% var) | 0.8566 | 0.5281 | 0.7880 | 0.6324 | 0.9092 |

*Table 7: Fair PCA comparisons across Random Forest (full & numeric-only PCA) and Logistic Regression (`tables/08_pca_vs_original_comparison.csv`).*

As shown in **Figure 12** and **Table 7**, fitting `PCA(n_components=0.95)` on `X_train` compressed 74 encoded features into 28 components (95.42% variance retained, 4.58% lost), and fitting PCA on the 10 numeric features alone compressed them to 8 components (97.8% variance retained, 2.2% lost). For `Tuned Random Forest`, both PCA variants slightly degraded F1 (0.6794 -> 0.6667 full PCA; 0.6559 numeric-only PCA) and ROC-AUC (0.9340 -> 0.9182 / 0.9144), likely because linear combinations blend high-signal predictors like `PageValues` with other axes, weakening axis-aligned tree splits and sacrificing direct feature interpretability. By contrast, pairing PCA (28 components) with `Tuned Logistic Regression` preserved nearly identical accuracy and discrimination (test F1 0.6324 vs. 0.6372; ROC-AUC 0.9092 vs. 0.9099), confirming that orthogonal compression aligns much better with linear models than with decision trees.

| Model Configuration | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Tuned RF (With `PageValues`) | 0.8828 | 0.5941 | 0.7932 | 0.6794 | 0.9340 |
| Tuned RF (Without `PageValues`) | 0.7743 | 0.3494 | 0.5131 | 0.4157 | 0.7836 |
| Tuned LR (Without `PageValues`) | 0.6383 | 0.2721 | 0.7827 | 0.4038 | 0.7599 |

*Table 8: Behavioral ablation comparing models trained with and without `PageValues` (`tables/11_no_pagevalues_comparison.csv`).*

**Table 8** isolates how much predictive power remains when `PageValues` is excluded. Removing `PageValues` reduces `Tuned Random Forest` test F1 from 0.6794 to 0.4157 and ROC-AUC from 0.9340 to 0.7836 (and `Tuned Logistic Regression` to F1 = 0.4038, ROC-AUC = 0.7599). Even without `PageValues`, an ROC-AUC of 0.7836 shows meaningful behavioral signal driven by `ProductRelated_Duration` (0.1045 permutation F1 drop), `ExitRates` (0.0947), `Month` (0.0552), and `ProductRelated` (0.0280), as illustrated in **Figure 14** (Section 6).

**Table 9** consolidates all 11 core/reduced/PCA configurations into one summary (`tables/09_final_model_summary.csv`).

| Model / Configuration | CV F1 (mean ± std) | Train F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | F1 Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Tuned Random Forest** | **0.6745 ± 0.0124** | **0.7654** | **0.8828** | **0.5941** | **0.7932** | **0.6794** | **0.9340** | **0.0860** |
| Tuned RF (Reduced 15 Features) | 0.6743 ± 0.0113 | 0.7581 | 0.8812 | 0.5891 | 0.7958 | 0.6771 | 0.9348 | 0.0810 |
| Random Forest (balanced) | 0.6784 ± 0.0210 | 0.9987 | 0.8923 | 0.6381 | 0.7199 | 0.6765 | 0.9255 | 0.3222 |
| Tuned RF (PCA 28 comps) | N/A (test eval) | 0.8129 | 0.8857 | 0.6132 | 0.7304 | 0.6667 | 0.9182 | 0.1462 |
| Random Forest (baseline) | 0.6187 ± 0.0165 | 1.0000 | 0.9033 | 0.7684 | 0.5471 | 0.6391 | 0.9239 | 0.3609 |
| Tuned Logistic Regression | 0.6199 ± 0.0240 | 0.6268 | 0.8587 | 0.5325 | 0.7932 | 0.6372 | 0.9099 | -0.0105 |
| Logistic Regression (balanced) | 0.6066 ± 0.0240 | 0.6155 | 0.8460 | 0.5050 | 0.7958 | 0.6179 | 0.9097 | -0.0024 |
| Decision Tree (baseline) | 0.5673 ± 0.0180 | 1.0000 | 0.8632 | 0.5571 | 0.6126 | 0.5835 | 0.7611 | 0.4165 |
| Logistic Regression (baseline) | 0.4956 ± 0.0282 | 0.4998 | 0.8869 | 0.7524 | 0.4136 | 0.5338 | 0.8996 | -0.0340 |
| KNN (`k=5`) | 0.4788 ± 0.0219 | 0.5983 | 0.8734 | 0.6622 | 0.3901 | 0.4909 | 0.7958 | 0.1074 |
| Dummy (Majority) | 0.0000 ± 0.0000 | 0.0000 | 0.8435 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |

*Table 9: Final consolidated summary of all 11 evaluated model configurations (`tables/09_final_model_summary.csv`).*

---

## 6. Discussion and Limitations

**Strongest Model and Feature Drivers:** Although `Tuned Random Forest` (test F1 = 0.6794) and `Random Forest (balanced)` (test F1 = 0.6765) sit within cross-validation noise and `Random Forest (balanced)` shows slightly higher mean CV F1 (0.6784 vs. 0.6745), `Tuned Random Forest` is the strongest model for deployment because hyperparameter regularization drastically curbs overfitting (train-test F1 gap of 0.0860 vs. 0.3222), halves CV variance (std 0.0124 vs. 0.0210), and achieves higher test ROC-AUC (0.9340) and recall (0.7932). **Figure 13** displays its encoded Gini importances and raw test-set permutation importances: `PageValues` dominates with a 0.4461 mean F1 drop when permuted, followed at a large distance by `Month` (0.0157) and `Administrative` (0.0076). When `PageValues` is removed (**Figure 14**, `tables/12_no_pagevalues_permutation_importance.csv`), pure browsing and session behaviors take over: `ProductRelated_Duration` (0.1045), `ExitRates` (0.0947), `Month` (0.0552), and `ProductRelated` (0.0280) are the primary behavioral predictors.

![Figure 13: Top 15 encoded Gini importances and raw test-set permutation importances for Tuned Random Forest.](figures/09_feature_importance.png)
*Figure 13: Model-based Gini importances (left) and raw test-set permutation importances (right) for `Tuned Random Forest`.*

![Figure 14: Top 12 permutation importances for Tuned Random Forest trained without PageValues.](figures/16_no_pagevalues_importance.png)
*Figure 14: Behavioral permutation importances (test F1 drop) when `PageValues` is excluded (`tables/12_no_pagevalues_permutation_importance.csv`).*

**Error Analysis in Business Context:** On the 2,441 test sessions, `Tuned Random Forest` produces TN = 1,852, TP = 303, FP = 207, and FN = 79. In practice, the 207 **false positives** represent non-purchasing visitors flagged as likely buyers; if used to trigger costly coupon discounts or sales outreach, those errors create unnecessary promotional spend. Conversely, the 79 **false negatives** represent missed buyers (20.68% of actual purchasers) who would not receive conversion assistance such as checkout nudges. Using our threshold analysis (**Figure 10**), a store can raise the cutoff (e.g., to 0.60, cutting false positives to improve precision to 0.6393) if discount costs are high, or retain 0.50 when capturing buyers is prioritized.

**Overfitting Assessment:** Unconstrained tree models severely overfit the training data (`Decision Tree` train F1 = 1.0000, gap 0.4165; baseline `Random Forest` train F1 = 1.0000, gap 0.3609; unconstrained `Random Forest (balanced)` train F1 = 0.9987, gap 0.3222). Constraining depth (`max_depth=16`) and leaf size (`min_samples_leaf=10`) reduced the gap to 0.0860, while `Tuned Logistic Regression` exhibited essentially zero variance gap (-0.0105).

**Dataset Limitations and Future Work:** First, the 84.37% vs. 15.63% imbalance limits maximum precision (0.5941 at 0.50 threshold). Second, the dataset covers a single year of isolated sessions without persistent user IDs, preventing sequence modeling across repeat visits. Third, `PageValues` reflects Google Analytics e-commerce page value computed from historical conversion paths; as our ablation confirms (ROC-AUC dropping from 0.9340 to 0.7836 without it), mid-session real-time deployment must avoid leaking late-funnel checkout page values. Future work should benchmark gradient-boosted trees (`XGBoost`/`LightGBM`) and `SMOTE` oversampling inside CV pipelines, and optimize thresholds directly against business profit matrices.

---

## 7. Conclusion

Visitor purchase intention (`Revenue`) in online shopping sessions is strongly predictable from session engagement and context (`Tuned Random Forest` achieved ROC-AUC = 0.9340, F1 = 0.6794, and 79.32% recall with a controlled 0.0860 overfitting gap). Across correlation analysis, hypothesis tests, and permutation importance, `PageValues` (0.4461 F1 drop, Spearman rho = 0.6257) is the dominant signal; when `PageValues` is removed, pure browsing behaviors—longer `ProductRelated_Duration`, lower `ExitRates`, `Month` seasonality (25.49% conversion in Nov), and `ProductRelated` page depth—still achieve ROC-AUC = 0.7836. Applying balanced class weights and regularizing Random Forest hyperparameters markedly improved buyer recall and controlled overfitting, whereas PCA slightly degraded tree performance while leaving Logistic Regression virtually unchanged.

---

## 8. References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31(10), 6893–6908. DOI: `10.1007/s00521-018-3523-0`.
2. UCI Machine Learning Repository: *Online Shoppers Purchasing Intention Dataset* (ID 468). https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
3. Kaggle Dataset Mirror: `henrysue/online-shoppers-intention`. https://www.kaggle.com/datasets/henrysue/online-shoppers-intention
4. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine Learning in Python (`v1.9.1`). *Journal of Machine Learning Research*, 12, 2825–2830.
5. McKinney, W. (2010). Data structures for statistical computing in Python (`pandas v3.0.5`). *Proceedings of the 9th Python in Science Conference*, 56–61. DOI: `10.25080/Majora-92bf1922-00a`.
6. Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., et al. (2020). Array programming with NumPy (`v2.5.1`). *Nature*, 585(7825), 357–362. DOI: `10.1038/s41586-020-2649-2`.
7. Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python (`v1.18.1`). *Nature Methods*, 17(3), 261–272. DOI: `10.1038/s41592-019-0686-2`.
8. Hunter, J. D. (2007). Matplotlib: A 2D graphics environment (`v3.11.2`). *Computing in Science & Engineering*, 9(3), 90–95. DOI: `10.1109/MCSE.2007.55`.
9. Waskom, M. L. (2021). seaborn: statistical data visualization (`v0.13.2`). *Journal of Open Source Software*, 6(60), 3021. DOI: `10.21105/joss.03021`.

---

## 9. Appendix: Full Categorical Frequency Table

**Table A1** provides the complete frequency counts and percentages for all categorical and coded nominal variables in the deduplicated dataset (`tables/02_categorical_frequencies.csv`).

| Column | Category | Count | % |
|---|---|---:|---:|
| `Month` | May | 3329 | 27.28 |
| `Month` | Nov | 2982 | 24.43 |
| `Month` | Mar | 1860 | 15.24 |
| `Month` | Dec | 1706 | 13.98 |
| `Month` | Oct | 549 | 4.50 |
| `Month` | Sep | 448 | 3.67 |
| `Month` | Aug | 433 | 3.55 |
| `Month` | Jul | 432 | 3.54 |
| `Month` | June | 285 | 2.34 |
| `Month` | Feb | 181 | 1.48 |
| `VisitorType` | `Returning_Visitor` | 10431 | 85.46 |
| `VisitorType` | `New_Visitor` | 1693 | 13.87 |
| `VisitorType` | `Other` | 81 | 0.66 |
| `Weekend` | `False` | 9346 | 76.58 |
| `Weekend` | `True` | 2859 | 23.42 |
| `OperatingSystems` | 2 | 6541 | 53.59 |
| `OperatingSystems` | 1 | 2549 | 20.88 |
| `OperatingSystems` | 3 | 2530 | 20.73 |
| `OperatingSystems` | 4 | 478 | 3.92 |
| `OperatingSystems` | 8 | 75 | 0.61 |
| `OperatingSystems` | 6 | 19 | 0.16 |
| `OperatingSystems` | 7 | 7 | 0.06 |
| `OperatingSystems` | 5 | 6 | 0.05 |
| `Browser` | 2 | 7883 | 64.59 |
| `Browser` | 1 | 2427 | 19.89 |
| `Browser` | 4 | 731 | 5.99 |
| `Browser` | 5 | 465 | 3.81 |
| `Browser` | 6 | 174 | 1.43 |
| `Browser` | 10 | 163 | 1.34 |
| `Browser` | 8 | 135 | 1.11 |
| `Browser` | 3 | 105 | 0.86 |
| `Browser` | 13 | 56 | 0.46 |
| `Browser` | 7 | 49 | 0.40 |
| `Browser` | 12 | 10 | 0.08 |
| `Browser` | 11 | 6 | 0.05 |
| `Browser` | 9 | 1 | 0.01 |
| `Region` | 1 | 4714 | 38.62 |
| `Region` | 3 | 2379 | 19.49 |
| `Region` | 4 | 1171 | 9.59 |
| `Region` | 2 | 1128 | 9.24 |
| `Region` | 6 | 801 | 6.56 |
| `Region` | 7 | 758 | 6.21 |
| `Region` | 9 | 505 | 4.14 |
| `Region` | 8 | 431 | 3.53 |
| `Region` | 5 | 318 | 2.61 |
| `TrafficType` | 2 | 3911 | 32.04 |
| `TrafficType` | 1 | 2388 | 19.57 |
| `TrafficType` | 3 | 2013 | 16.49 |
| `TrafficType` | 4 | 1066 | 8.73 |
| `TrafficType` | 13 | 728 | 5.96 |
| `TrafficType` | 10 | 450 | 3.69 |
| `TrafficType` | 6 | 443 | 3.63 |
| `TrafficType` | 8 | 343 | 2.81 |
| `TrafficType` | 5 | 260 | 2.13 |
| `TrafficType` | 11 | 247 | 2.02 |
| `TrafficType` | 20 | 193 | 1.58 |
| `TrafficType` | 9 | 41 | 0.34 |
| `TrafficType` | 7 | 40 | 0.33 |
| `TrafficType` | 15 | 37 | 0.30 |
| `TrafficType` | 19 | 17 | 0.14 |
| `TrafficType` | 14 | 13 | 0.11 |
| `TrafficType` | 18 | 10 | 0.08 |
| `TrafficType` | 16 | 3 | 0.02 |
| `TrafficType` | 12 | 1 | 0.01 |
| `TrafficType` | 17 | 1 | 0.01 |
| `Revenue` | `False` | 10297 | 84.37 |
| `Revenue` | `True` | 1908 | 15.63 |

*Table A1: Full frequency distribution of categorical and coded nominal columns (`tables/02_categorical_frequencies.csv`).*

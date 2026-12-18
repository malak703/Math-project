# Project Explanation and Discussion Q&A

## 1. The project in one minute

> Our project predicts whether an online shopping session will end in a purchase. We use browsing activity and session information from the Online Shoppers Purchasing Intention dataset. After removing exact duplicates, we have 12,205 sessions and 17 input features. Only about 15.6% of sessions lead to a purchase, so accuracy alone is misleading. We compare several classification models using stratified cross-validation, then evaluate them on a held-out test set. Our selected model is a tuned Random Forest, with test F1 of 0.6794 and ROC-AUC of 0.9340. PageValues is the strongest predictor, but removing it still leaves useful predictive information in browsing duration, exit rates, and month. The project demonstrates prediction and association; it does not prove that changing these features causes purchases.

This guide explains the implementation in [project.ipynb](project.ipynb), the saved CSV results, and the figures used in [report.md](report.md). Numbers describe the existing saved experiment, not a new training run. Notebook cell numbers below count **all cells from 1**, including Markdown cells, rather than execution counters such as `In [12]`.

## 2. Idea, research question, and target

**Research question:** Which browsing behaviors and session characteristics help predict whether a shopping session results in a purchase?

**Task:** Supervised binary classification. It is supervised because past sessions already have known outcomes. It is binary because there are two outcomes.

**Target:** `Revenue`, encoded as `0` for no purchase and `1` for purchase. Despite its name, this column does not contain a monetary revenue amount. The project predicts purchase occurrence, not spending, product choice, or future customer lifetime value.

**Inputs:** Page counts, time spent on page types, engagement statistics, and context such as month and visitor type.

**Project objectives:** Understand the dataset, compare predictive methods fairly, improve detection of the minority purchase class, control overfitting, explain the model, and investigate how much performance depends on `PageValues`.

**Possible application:** Prioritize sessions for further analysis or assistance. A high purchase probability does not establish that a coupon would cause an additional purchase. The effectiveness of an intervention would need its own experiment.

## 3. Repository map

| File or folder | Purpose |
|---|---|
| [project.ipynb](project.ipynb) | Executable analysis: cleaning, visualization, modeling, evaluation, and export. |
| [online_shoppers_intention.csv](online_shoppers_intention.csv) | Raw session dataset used by the notebook. |
| [report.md](report.md) / [report.pdf](report.pdf) | Written academic report and its PDF version. |
| [figures](figures) | Fourteen saved PNG figures. Filename prefixes do not match report figure numbers. |
| [tables](tables) | Twelve CSV tables containing descriptive statistics and experiment results. |
| [best_model.joblib](best_model.joblib) | Saved fitted preprocessing-and-classifier pipeline, exported in cell 27. |
| This file | Explanation and oral discussion preparation. |

## 4. Data explained

The repository identifies the source as the **Online Shoppers Purchasing Intention Dataset**, UCI dataset 468, also available through the Kaggle mirror `henrysue/online-shoppers-intention`. One row represents a session, not an individual page or a product.

| Property | Raw data | After deduplication |
|---|---:|---:|
| Sessions | 12,330 | 12,205 |
| Columns | 18 | 18 |
| Input features | 17 | 17 |
| Purchase sessions | 1,908 | 1,908 |
| Non-purchase sessions | 10,422 | 10,297 |
| Purchase percentage | 15.47% | 15.63% |

There are 125 exact duplicate rows. The inspection finds no missing values and no negative values in the numeric predictors. An exact match is treated as a duplicate for this experiment, although identical feature values alone cannot prove that two real sessions were the same event.

### Every column

| Column | Meaning | Treatment in the model |
|---|---|---|
| `Administrative` | Number of administrative pages visited. | Numeric count. |
| `Administrative_Duration` | Time spent on administrative pages. | Numeric duration. |
| `Informational` | Number of informational pages visited. | Numeric count. |
| `Informational_Duration` | Time spent on informational pages. | Numeric duration. |
| `ProductRelated` | Number of product-related pages visited. | Numeric count. |
| `ProductRelated_Duration` | Time spent on product-related pages. | Numeric duration. |
| `BounceRates` | Aggregated bounce-rate information for pages in the session. | Numeric rate. |
| `ExitRates` | Aggregated exit-rate information for pages in the session. | Numeric rate. |
| `PageValues` | Analytics page-value measure associated with conversion activity. | Numeric; its availability at prediction time needs special scrutiny. |
| `SpecialDay` | Closeness to a special shopping day, on a 0–1 scale. | Numeric. |
| `Month` | Month of the session. | Categorical. |
| `OperatingSystems` | Operating-system category code. | Categorical, despite integer storage. |
| `Browser` | Browser category code. | Categorical, despite integer storage. |
| `Region` | Region category code. | Categorical, despite integer storage. |
| `TrafficType` | Traffic-source category code. | Categorical, despite integer storage. |
| `VisitorType` | New visitor, returning visitor, or other. | Categorical. |
| `Weekend` | Whether the session occurs on a weekend. | Categorical Boolean converted to string. |
| `Revenue` | Whether the session results in a purchase. | Target, excluded from inputs. |

The notebook groups ten columns as numeric; some are counts rather than continuous measurements. Seven columns are categorical. Do not interpret category code `10` as ten times category code `1`, or assign named browsers or locations to codes without a source mapping.

The observed month categories are Feb, Mar, May, June, Jul, Aug, Sep, Oct, Nov, and Dec. Missing month categories are not evidence of zero sales in those months.

### Cleaning and exploration choices

- `drop_duplicates().reset_index(drop=True)` removes repeated complete rows and resets row labels before splitting.
- Numeric outliers are flagged using the interquartile range, but retained. Long sessions may be legitimate; an outlier flag alone is not evidence of an error.
- Median numeric imputation and most-frequent categorical imputation are included in the pipeline even though the supplied dataset has no missing values.
- Counts, durations, and values are strongly skewed. Means can be much larger than medians.
- `np.log1p(x)` means `log(1 + x)` and makes several boxplots easier to read while allowing zeros. **This is a plotting transformation; the main predictive pipeline does not log-transform these columns.**
- Boxplots use `showfliers=False`, which hides plotted outlier points without removing the underlying records.

## 5. How the code works

### Overall flow

```text
Load CSV → inspect quality → remove duplicates → explore data
    → separate inputs X and target y → stratified 80/20 split
    → preprocessing inside each training/CV pipeline
    → baseline models → imbalance handling → hyperparameter search
    → selected pipeline → held-out evaluation → save pipeline
    → supplemental interpretation, reduction, thresholds, PCA, and ablation
```

### Notebook walkthrough

| Cells | What happens | Why it matters |
|---|---|---|
| 1–3 | Import packages, set seed 42 and paths, create output directories, load CSV. | Establishes a repeatable starting point. |
| 4–6 | `data_quality_summary` checks missingness, duplicates, distributions, outliers, categories, and target counts; duplicates are removed. | Establishes the modeling dataset. |
| 7–11 | Plot target/categories, boxplots, Pearson correlations; calculate initial statistical tests. | Explores imbalance and associations. |
| 12–13 | Define `X`, `y`, feature groups, and `build_preprocessor`. | Separates target from predictors and defines transformations. |
| 14–15 | Split into 9,764 training and 2,441 test sessions with `stratify=y`. | Preserves approximately the purchase ratio in both partitions. |
| 16–17 | Define five-fold CV, scoring, and `evaluate_models_cv`; compare baseline models. | Compares different learning approaches using training data. |
| 18–19 | Compare balanced classifiers and distance-weighted KNN; optionally run SMOTE. | Investigates minority-class detection. |
| 20–21 | Search RF and LR hyperparameters, compare tuned models, assign `best_pipeline`. | Chooses parameters using CV F1. |
| 22–23 | `evaluate_on_test` produces metrics, a classification report, and evaluation plots. | Measures performance on held-out sessions. |
| 24–25 | `plot_feature_importance` compares encoded importances with raw-column permutation importance. | Explains model dependence on features. |
| 26–27 | Save/load pipeline with Joblib and check five example predictions match. | Demonstrates persistence of the fitted pipeline. |
| 28–32 | Export descriptive tables; calculate Spearman correlations and formal hypothesis tests. | Supplies supporting mathematical analysis. |
| 33–37 | Compare reduced features, evaluate nine core models, plot learning/ROC curves, and investigate thresholds. | Tests simplification, generalization, and decision tradeoffs. |
| 38–41 | Export tuning results, compare full PCA, and assemble the consolidated summary. | Documents additional representations and errors. |
| 42–46 | Add training-only feature evidence, grouped Chi-square checks, broader PCA comparisons, and no-`PageValues` models. | Refines interpretation and examines reliance on the strongest feature. |

### Libraries and responsibilities

| Library | Role |
|---|---|
| pandas | Read CSVs, select columns, group sessions, and export tables. |
| NumPy | Arrays, logarithms, numeric ranges, and probability thresholds. |
| Matplotlib / seaborn | Charts, heatmaps, boxplots, and figure files. |
| SciPy | Mann–Whitney U, Chi-square, and Shapiro–Wilk tests. |
| scikit-learn | Pipelines, preprocessing, classifiers, CV, search, metrics, PCA, and permutation importance. |
| Joblib | Save and reload the fitted pipeline. |
| XGBoost / imbalanced-learn | Optional branches enabled only when those packages import successfully. |

### Preprocessing, line by line in plain language

`X = df_clean[NUM_COLS + CAT_COLS].copy()` builds the input table. `y = df_clean[TARGET_COL].astype(int)` converts the outcome to 0/1. Converting categorical inputs to strings tells the encoder that their values are labels.

`build_preprocessor(num_cols, cat_cols)` returns a `ColumnTransformer` with two branches:

1. Numeric: `SimpleImputer(strategy='median')`, then `StandardScaler()`.
2. Categorical: `SimpleImputer(strategy='most_frequent')`, then `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.

The branches are combined into one matrix; other columns are dropped. On the saved full training fit, the 17 raw inputs become **74 encoded features**: ten numeric columns plus categorical indicator columns. A fold with different observed categories can have a different encoded width.

`Pipeline([('prep', ...), ('model', ...)])` connects preprocessing to classification. During CV, transformations learn only from that fold's training portion. This prevents validation information from entering learned means, scales, imputations, and category vocabularies.

`handle_unknown='ignore'` prevents a new category from crashing prediction; it produces zeros for that category's indicator group. It does not mean the model has learned how that unseen category behaves.

### Important functions and syntax

| Code | Explanation |
|---|---|
| `fit(X, y)` | Learn preprocessing/model parameters from training examples. |
| `transform(X)` | Apply transformations already learned. |
| `predict(X)` | Return class labels using the estimator's default decision rule. |
| `predict_proba(X)[:, 1]` | Extract the probability score for class 1, purchase. |
| `clone(estimator)` | Create an unfitted estimator with the same settings. |
| `cross_validate(...)` | Fit/evaluate fresh estimators over folds and return metrics. |
| `cross_val_predict(..., method='predict_proba')` | Produce out-of-fold probabilities for training rows. |
| `named_steps['model']` | Access the classifier inside a named pipeline step. |
| `model__max_depth` | Address a parameter inside the pipeline's `model` step. |
| `n_jobs=-1` | Request use of all available CPU workers for supported operations. |
| `random_state=42` | Fix supported random choices; it does not guarantee identical results across all software versions. |

## 6. Models and why they were compared

| Model | Basic idea | What this experiment shows |
|---|---|---|
| Majority Dummy | Always predict the most frequent class. | High accuracy can coexist with zero buyer detection. |
| Logistic Regression (LR) | Fit a linear score and convert it to a probability with a sigmoid. | Simple, useful baseline; weighting substantially improves recall. |
| Decision Tree | Learn a sequence of feature-threshold decisions. | Captures nonlinear rules, but the unrestricted tree memorizes training examples. |
| KNN, `k=5` | Predict from five nearby training examples. | Depends on distance and scaling; minority recall is relatively low here. |
| Random Forest (RF) | Average predictions from many randomized trees trained on bootstrap samples. | Captures interactions and benefits from regularization and weighting. |

The main results table contains **nine configurations**, not nine unrelated algorithms: several entries are balanced or tuned versions of the same family. The earlier imbalance experiment also tries a balanced tree and distance-weighted KNN. KNN's `weights='distance'` gives nearby neighbors more influence; it is not inverse-class-frequency weighting.

### Class imbalance

Balanced class weights use the idea `weight(class c) = N / (K × N_c)`, where `K` is the number of classes. The rarer purchase class receives more weight. This changes training, not the observed number of buyers. `balanced_subsample` recalculates weights within each tree's bootstrap sample.

Weighting typically trades some precision for recall here. It does not guarantee an improvement for every model or metric. The notebook has optional SMOTE code, but the saved core comparison is based on the configurations listed in its results table; do not claim SMOTE or XGBoost results without the corresponding executed outputs.

### Hyperparameter tuning

RF uses `RandomizedSearchCV` to sample **15 combinations** from the configured search space, evaluated with five-fold CV and `scoring='f1'`. This is not an exhaustive search. LR uses `GridSearchCV` over five `C` values and two class-weight options, making **ten combinations**.

The reported tuned RF settings are:

| Parameter | Value | Meaning |
|---|---|---|
| `n_estimators` | 350 | Number of trees. |
| `max_depth` | 16 | Maximum depth of each tree. |
| `min_samples_split` | 5 | Minimum examples required to split an internal node. |
| `min_samples_leaf` | 10 | Minimum examples in a leaf; discourages memorizing tiny groups. |
| `max_features` | 0.5 | Consider a fraction of encoded features at each split. |
| `class_weight` | `balanced_subsample` | Compensate for imbalance within bootstrap samples. |

Tuned LR uses `C=0.01` and balanced weights. Smaller `C` means stronger regularization. The baseline LR is already regularized; it should not be described as an unregularized model.

Cell 21 selects the higher-CV-F1 model **among the two tuned candidates**. It does not select the maximum-CV-F1 entry across every configuration in the later summary.

## 7. Mathematics and evaluation

### Core formulas

| Concept | Formula / interpretation |
|---|---|
| Standardization | `z = (x - training_mean) / training_standard_deviation`. Makes numeric scales comparable. |
| Logistic probability | `p = 1 / (1 + exp(-(b + wᵀx)))`. Converts a linear score to a value between 0 and 1. |
| Euclidean distance | `d(x, z) = sqrt(sum_j (x_j - z_j)^2)`. Explains KNN's sensitivity to scale. |
| Gini impurity | `1 - sum_c p_c^2`. Measures class mixing in a tree node. |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)`. Overall fraction classified correctly. |
| Precision | `TP / (TP + FP)`. Of predicted buyers, how many actually bought? |
| Recall | `TP / (TP + FN)`. Of actual buyers, how many were detected? |
| F1 | `2 × precision × recall / (precision + recall)`. Harmonic mean of precision and recall. |
| False positive rate | `FP / (FP + TN)`. Fraction of non-buyers incorrectly flagged. |
| Pearson correlation | `cov(X,Y) / (sd(X) × sd(Y))`. Linear association. |
| Spearman correlation | Pearson correlation of ranks. Monotonic association, less sensitive to extreme magnitudes. |
| Chi-square statistic | `sum_cells (observed - expected)^2 / expected`. Tests categorical independence. |
| PCA variance retention | Sum of retained component eigenvalues divided by the sum of all eigenvalues. |

ROC plots recall against false positive rate over thresholds. **ROC-AUC 0.9340 is a ranking measure, not 93.40% classification accuracy.** AUC can be interpreted as how often a randomly chosen buyer receives a higher score than a randomly chosen non-buyer, with ties handled appropriately.

Precision–recall plots focus on positive-class detection. The notebook computes `average_precision_score`, reported as **AP = 0.7516**. Although a field is named `pr_auc`, this value is average precision, not a trapezoidal integration of the PR curve. The no-skill PR reference is approximately the positive prevalence, 0.1565 on the test set.

### Confusion matrix of the selected model

Rows are actual outcomes; columns are predicted outcomes at the default decision rule.

| Actual / predicted | No purchase | Purchase |
|---|---:|---:|
| No purchase | TN = 1,852 | FP = 207 |
| Purchase | FN = 79 | TP = 303 |

There are 382 actual buyers and 2,059 actual non-buyers in the 2,441 test sessions.

- Precision: `303 / (303 + 207) = 0.5941`.
- Recall: `303 / (303 + 79) = 0.7932`.
- F1: `2 × 303 / (2 × 303 + 207 + 79) = 0.6794`.
- Accuracy: `(1,852 + 303) / 2,441 = 0.8828`.

A false positive could produce unnecessary targeting if the score triggers a costly action. A false negative is a buyer the model did not identify. These are classification errors; the experiment does not measure money lost or additional sales caused by intervention.

### Statistical tests

For Chi-square, the null hypothesis is that a categorical feature and purchase outcome are independent. The refined check groups levels below 2% when raw expected counts are too small. All saved grouped checks meet the notebook's minimum-expected-count criterion of five.

In [the grouped results](tables/10_chi2_assumptions_grouped.csv), Month, VisitorType, Weekend, OperatingSystems, and TrafficType have p-values below 0.05. Browser after grouping (`p=0.1657`) and Region (`p=0.2883`) do not. The separate **training-only** Region test has `p=0.5752`; these differ because they use different subsets.

For Mann–Whitney U, the notebook compares numeric values between buyers and non-buyers without assuming normality. The formal `PageValues` analysis rejects identical distributions. Do not describe it as a pure test of medians unless additional distribution-shape assumptions hold. A displayed p-value of zero can reflect numerical underflow, not mathematical proof that the null hypothesis is impossible.

P-values do not measure effect size or prove causality. These are exploratory tests across multiple features, without a documented multiple-testing correction.

## 8. Results to know for the discussion

The values below are rounded from [the saved comparison table](tables/06_all_models_test_and_cv_comparison.csv).

| Configuration | Test accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Tuned Random Forest | 0.8828 | 0.5941 | 0.7932 | 0.6794 | 0.9340 |
| Balanced Random Forest | 0.8923 | 0.6381 | 0.7199 | 0.6765 | 0.9255 |
| Baseline Random Forest | 0.9033 | 0.7684 | 0.5471 | 0.6391 | 0.9239 |
| Tuned Logistic Regression | 0.8587 | 0.5325 | 0.7932 | 0.6372 | 0.9099 |
| Balanced Logistic Regression | 0.8460 | 0.5050 | 0.7958 | 0.6179 | 0.9097 |
| Decision Tree | 0.8632 | 0.5571 | 0.6126 | 0.5835 | 0.7611 |
| Baseline Logistic Regression | 0.8869 | 0.7524 | 0.4136 | 0.5338 | 0.8996 |
| KNN | 0.8734 | 0.6622 | 0.3901 | 0.4909 | 0.7958 |
| Majority Dummy | 0.8435 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |

**Why favor tuned RF?** Its train–test F1 gap is 0.0860, compared with 0.3222 for balanced RF. It also has higher test recall and ROC-AUC. However, balanced RF has slightly higher mean CV F1 (`0.6784` versus `0.6745`), and their small test F1 difference is not evidence of statistically established superiority. Fold standard deviations are descriptive variability measures, not confidence intervals for the difference.

### Additional experiments

| Experiment | Result | Interpretation |
|---|---|---|
| Remove `BounceRates` and `Region` | Reduced model CV F1 0.6743 vs. full 0.6745; test F1 0.6771. | Similar performance with 15 inputs; main pipeline retains 17. |
| Raise threshold to 0.60 | Precision 0.6393, recall 0.7330, F1 0.6829. | Fewer predicted buyers, higher precision, lower recall. |
| Full PCA + RF | 74 encoded columns → 28 components; test F1 0.6667. | Compression retains 95.42% variance but weakens RF performance here. |
| Numeric-only PCA + RF | Ten numeric columns → eight components, plus categorical encoding; F1 0.6559. | Numeric compression also reduces performance here. |
| Full PCA + LR | F1 0.6324 vs. original LR 0.6372. | Much smaller change for this linear model. |
| Remove `PageValues`, RF | F1 0.4157; ROC-AUC 0.7836. | Substantial dependence on page value, with residual behavioral signal. |
| Remove `PageValues`, LR | F1 0.4038; ROC-AUC 0.7599. | The dependence is not unique to RF. |

PCA preserves predictor variance, not necessarily information relevant to purchase outcomes. The full pipeline scales numeric columns but leaves one-hot indicators at 0/1, so this PCA is not performed on a matrix where every encoded column has unit variance. The PCA and ablation variants reuse tuned settings; they were not each independently retuned for their new representation.

## 9. Every figure explained

The headings follow **report figure numbers**. Links use the actual filenames. For an oral explanation, state what is plotted, what pattern appears, and what conclusion is justified.

### Figure 1 — Class distribution and categorical conversion rates

![Target distribution and categorical purchase rates](figures/01_eda_target_and_categoricals.png)

The first panel counts sessions; the remaining panels show purchase percentages within each category. Purchases are rare, November's conversion rate is about 25.49%, and new visitors convert at about 24.93% versus 14.09% for returning visitors. A conversion percentage is not a traffic count. These differences are associations, not evidence that the category itself causes a purchase.

**Say:** “This figure motivates imbalance-aware evaluation and shows that calendar and visitor context may help prediction.”

### Figure 2 — Numeric distributions by purchase outcome

![Numeric boxplots](figures/02_eda_numeric_boxplots.png)

Each panel compares one feature for non-buyers and buyers. The box contains the middle 50% of observations and the line marks the median. Several panels use `log1p` values. Buyers tend to have higher page values and product engagement, and lower exit/bounce rates. Overlap shows that no simple threshold perfectly separates the groups.

**Say:** “PageValues shows the clearest separation, but the distributions overlap and some axes are transformed for readability.”

### Figure 3 — Pearson heatmap

![Pearson heatmap](figures/03_eda_pearson_heatmap.png)

Rows and columns are numeric features plus the 0/1 target; color and numbers indicate linear correlation. The duplicated upper triangle is hidden. `PageValues` correlates with Revenue at about 0.4919. `BounceRates` and `ExitRates` correlate at about 0.9021, suggesting redundancy.

**Say:** “This measures linear association and highlights correlated inputs; it does not show causal effects.”

### Figure 4 — Spearman heatmap

![Spearman heatmap](figures/10_spearman_correlation_heatmap.png)

This uses ranks instead of original magnitudes. `PageValues` has a Revenue correlation of about 0.6257. The stronger rank association is consistent with a relationship that is not captured fully by a straight-line measure. Neither heatmap treats arbitrary category codes as meaningful numeric scales.

**Say:** “Spearman complements Pearson because many engagement variables are skewed.”

### Figure 5 — Baseline cross-validation comparison

![Baseline CV comparison](figures/04_baseline_cv_comparison.png)

The x-axis lists models and the bars compare CV F1, ROC-AUC, recall, and precision. These are training-set validation results, not held-out test results. The dummy baseline exposes why a model must be assessed on its ability to identify buyers.

**Say:** “We compare multiple metrics because models can trade precision against recall.”

### Figure 6 — Imbalance handling

![Imbalance comparison](figures/05_imbalance_cv_comparison.png)

The two panels compare recall and F1 before and after imbalance handling. RF CV recall increases from about 0.5172 to 0.7182, and its F1 increases from 0.6187 to 0.6784. KNN's altered configuration uses distance weighting, so not every bar represents class weighting.

**Say:** “Weighting helps detect more buyers in this experiment, with metric-specific tradeoffs.”

### Figure 7 — Confusion matrices for nine configurations

![All model confusion matrices](figures/11_all_models_confusion_matrices.png)

Each panel uses actual classes on rows and predictions on columns. Compare false negatives and false positives as well as correct predictions. The dummy predicts no purchases; tuned RF finds more buyers than baseline RF but produces more false positives.

**Say:** “These counts translate abstract scores into the kinds of errors each model makes.”

### Figure 8 — Selected model evaluation

![Best model evaluation](figures/08_best_model_test_evaluation.png)

The panels show the confusion matrix, ROC curve, and precision–recall curve. The matrix describes the default decision rule; the curves describe many thresholds. Tuned RF reaches ROC-AUC 0.9340 and AP 0.7516. The PR baseline is the test purchase prevalence, approximately 0.1565.

**Say:** “The model ranks sessions well, but at its default threshold only about 59.4% of predicted buyers are actual buyers.”

### Figure 9 — ROC comparison

![ROC curves](figures/13_all_models_roc_curves.png)

Six representative models are compared on the same test set. The x-axis is false positive rate and the y-axis is recall. Higher AUC indicates better overall ranking; the diagonal is random ranking. Higher AUC does not imply that one curve is superior at every threshold or operating cost.

**Say:** “Tuned RF has the strongest overall ROC-AUC among these compared models.”

### Figure 10 — Threshold analysis

![Threshold analysis](figures/14_threshold_analysis.png)

The x-axis is the probability cutoff; the lines show precision, recall, and F1 calculated from training out-of-fold predictions. Thresholds from 0.10 to 0.90 are examined in steps of 0.01. The chosen cutoff is 0.60. Recall decreases as the cutoff rises; precision generally improves here but need not be perfectly monotonic.

**Say:** “We chose the threshold using training predictions generated out of fold, then reported its test performance.”

### Figure 11 — Learning curve

![Learning curve](figures/12_best_model_learning_curve.png)

The x-axis is training size within each CV fold, not the total dataset size. Lines show mean training and validation F1; shaded bands show fold standard deviations. Validation F1 stays roughly around 0.665–0.675. The remaining gap suggests some overfitting.

**Say:** “For the sample sizes and feature set tested, additional rows give limited validation improvement; this does not prove that more or better data could never help.”

### Figure 12 — PCA explained variance

![PCA explained variance](figures/15_pca_explained_variance.png)

The x-axis counts principal components; the y-axis shows cumulative explained variance. Twenty-eight components retain about 95.42% of the variance in the 74-column encoded training matrix. The curve does not measure classification accuracy.

**Say:** “PCA compresses the representation, but retained variance is not the same as retained predictive performance.”

### Figure 13 — Feature importance

![Feature importance](figures/09_feature_importance.png)

The left panel shows encoded-feature impurity importance; the right shows the mean test F1 decrease after shuffling a raw input column. Error bars summarize variability across repeated shuffles. Shuffling `PageValues` reduces F1 by about 0.4461, much more than other features.

Impurity importance can favor variables with many possible splits. Correlated features can share or mask importance. Permutation importance measures model dependence, not causation; a near-zero result does not prove that a variable is universally useless.

**Say:** “The model depends heavily on PageValues, so we test what remains when that feature is removed.”

### Figure 14 — Importance without PageValues

![Importance without PageValues](figures/16_no_pagevalues_importance.png)

This repeats permutation analysis after training RF without `PageValues`. Product-related duration, exit rates, month, and product page count become leading signals. Their approximate F1 decreases are 0.1045, 0.0947, 0.0552, and 0.0280. These are importance values for a different model with a different baseline F1.

**Say:** “Behavioral signal remains, although overall prediction is substantially weaker without PageValues.”

## 10. Saved tables: where to find supporting evidence

| Table | What it supports |
|---|---|
| [01 — Numeric descriptive statistics](tables/01_numeric_descriptive_stats.csv) | Counts, means, standard deviations, medians, and ranges. |
| [02 — Categorical frequencies](tables/02_categorical_frequencies.csv) | Counts and percentages for category levels and the target. |
| [03 — Correlations with Revenue](tables/03_numeric_correlations_with_revenue.csv) | Pearson and Spearman associations with the target. |
| [04 — Spearman matrix](tables/04_spearman_correlation_matrix.csv) | Rank correlations among numeric variables. |
| [05 — Feature reduction](tables/05_feature_reduction_comparison.csv) | Full versus reduced input sets. |
| [06 — All core models](tables/06_all_models_test_and_cv_comparison.csv) | Nine configurations, CV variation, train/test metrics, and gaps. |
| [07 — Tuning comparison](tables/07_tuning_before_after_test.csv) | Baseline, balanced, and tuned RF/LR results. |
| [08 — PCA comparison](tables/08_pca_vs_original_comparison.csv) | Five final original/PCA configurations; cell 45 replaces the earlier two-row export. |
| [09 — Consolidated summary](tables/09_final_model_summary.csv) | Eleven core/reduced/full-PCA entries; it does not include every later experiment. |
| [10 — Chi-square assumptions](tables/10_chi2_assumptions_grouped.csv) | Expected counts and tests after grouping rare categories where needed. |
| [11 — No-PageValues comparison](tables/11_no_pagevalues_comparison.csv) | Performance when removing the strongest predictor. |
| [12 — No-PageValues importance](tables/12_no_pagevalues_permutation_importance.csv) | Behavioral drivers after ablation. |

## 11. Limitations and precise claims

1. **Availability at prediction time:** `PageValues` is conversion-related. The CSV alone does not establish how it was computed relative to the intended prediction moment. An early-session application must verify this and also avoid using final-session counts/durations that would not yet exist.
2. **Exploration before splitting:** EDA and some hypothesis tests use the entire cleaned dataset. Pipeline fitting is isolated by training folds, but it would be too strong to claim the entire research process never looked at test information. A stricter future experiment would reserve the test set before exploration and feature decisions.
3. **Repeated test comparisons:** Several supplemental variants are evaluated on the same test set. Treat these comparisons as exploratory; further choices based on them need a fresh evaluation set.
4. **CV after parameter selection:** The tuned CV scores reuse the training data and fold scheme used for search. They are not nested-CV estimates of the whole selection procedure. Likewise, threshold OOF predictions use already-selected hyperparameters.
5. **Feature-selection evidence:** Cell 43's Region permutation probe uses the first validation fold inside the training set, not an average of permutation importance over five folds. Its comments should not be mistaken for an out-of-bag experiment.
6. **Generalization:** The random split estimates performance on similar sessions. It does not demonstrate performance on another store or a future time period. Exact timestamps and persistent user identifiers are not supplied in these inputs.
7. **Probability calibration:** A high AUC does not establish that a score of 0.80 means an 80% purchase frequency. Calibration is not evaluated in the notebook.
8. **Imbalance and precision:** Imbalance makes evaluation harder; it does not impose a mathematical maximum precision of 0.5941. That is this model's observed precision at this decision rule.
9. **Model selection uncertainty:** Tiny F1 differences do not establish a reliable winner. No formal paired significance analysis or confidence interval for model differences is supplied.
10. **Missing-data handling:** All categorical values are converted to strings before the imputer. On future data, missing values could become literal string categories. The current no-missing dataset does not test this edge case.

Reasonable next experiments include a genuinely untouched or temporal evaluation set, explicit prediction-time feature definitions, probability calibration, and thresholds based on measured intervention costs. These are future work, not completed parts of this project.

## 12. Running and using the project

Open `project.ipynb` in a Jupyter-compatible environment with the repository root as the working directory, and run cells from top to bottom. Required packages include NumPy, pandas, Matplotlib, seaborn, SciPy, scikit-learn, Joblib, and a notebook environment. The repository does not include a pinned dependency file, so exact environment reproducibility is not established here.

The optional XGBoost and imbalanced-learn imports change which early experiments run. Model searches and repeated CV can take substantial time. Running the notebook writes the figures, tables, and model file again. The setup also suppresses warnings, which can hide useful convergence or compatibility messages during troubleshooting.

The saved artifact includes preprocessing and the classifier. It is exported before the later threshold experiment; **it does not store the suggested 0.60 cutoff as a custom prediction policy**. The following illustrates inference using the repository's trusted model artifact and the same categorical preparation as training:

```python
import joblib
import pandas as pd

pipeline = joblib.load('best_model.joblib')
rows = pd.read_csv('online_shoppers_intention.csv').head(5)
X_new = rows.drop(columns='Revenue').copy()
categorical = [
    'Month', 'VisitorType', 'Weekend',
    'OperatingSystems', 'Browser', 'Region', 'TrafficType',
]
for col in categorical:
    X_new[col] = X_new[col].astype(str)

default_labels = pipeline.predict(X_new)
purchase_scores = pipeline.predict_proba(X_new)[:, 1]
labels_at_060 = (purchase_scores >= 0.60).astype(int)
```

This is an inference illustration, not new validation: these rows come from the original dataset. Supply all expected raw input columns with compatible values. The notebook's reload assertion checks five labels; it is a persistence sanity check, not a complete deployment test.

## 13. Discussion questions and suggested answers

### Project and data

**Q1. What is the main idea?**  
Predict purchase occurrence from browsing behavior and session context, compare classification methods, and explain which inputs the model relies on.

**Q2. What exactly are you predicting?**  
The Boolean `Revenue` outcome for a session. We are not predicting the amount spent.

**Q3. Why is this classification rather than regression?**  
The target is one of two classes. A probability score is produced, but the observed label is purchase or no purchase.

**Q4. What does one row represent?**  
One shopping session summarized by its activity and context.

**Q5. How many examples and features do you have?**  
12,330 raw sessions, 12,205 after removing 125 exact duplicates, with 17 inputs and one target.

**Q6. Why remove duplicates before splitting?**  
To reduce the risk that identical records appear on both sides of an evaluation split. We acknowledge that identical values do not independently prove duplicated real events.

**Q7. Why retain outliers?**  
Extreme browsing activity can be real. We found no basis for deleting every statistically unusual observation, and tree models can handle nonlinear relationships without requiring normal input distributions.

**Q8. Why are Browser and Region categorical?**  
Their numbers identify categories. Differences between the numbers do not represent meaningful distances or quantities.

### Code and experimental design

**Q9. Why use a pipeline?**  
It keeps preprocessing and estimation together and refits learned transformations inside each training fold, reducing preprocessing leakage.

**Q10. What is data leakage?**  
Using information unavailable during genuine prediction, such as fitting transformations on validation data or using a feature measured after the event being predicted.

**Q11. Why standardize?**  
LR regularization, KNN distance, and PCA variance depend on scale. A duration measured in thousands should not dominate a small rate merely because of its units.

**Q12. Do Random Forests require scaling?**  
Usually not: tree splits depend on ordering. The shared numeric scaling makes comparisons consistent with methods that do need it.

**Q13. What does one-hot encoding do?**  
It creates indicator columns for categories, avoiding a false numerical ordering. The full training fit produces 74 total encoded columns.

**Q14. What happens to a previously unseen category?**  
The encoder ignores it by making that category group's indicators zero. This prevents an error but does not provide learned behavior for the new category.

**Q15. Why use stratification?**  
To preserve approximately the purchase/non-purchase ratio in both the holdout split and each validation fold.

**Q16. What is five-fold cross-validation?**  
Divide training data into five parts, train on four and validate on the remaining part, then repeat until every part has been validation data. We summarize the five scores.

**Q17. Is CV the same as the test set?**  
No. CV supports development using the training partition. The separate test partition evaluates held-out performance, although repeated supplemental test comparisons remain exploratory.

**Q18. Why set the seed to 42?**  
To make supported random operations repeatable. The number itself has no special statistical meaning.

**Q19. Did you use neural networks, SMOTE, or XGBoost?**  
There is no neural-network experiment. SMOTE and XGBoost are optional notebook branches; the reported core comparison covers Dummy, LR, Decision Tree, KNN, and RF configurations. We should only claim optional results when executed outputs support them.

### Models and metrics

**Q20. Why is accuracy insufficient?**  
Predicting no purchase for everyone already gives 84.35% test accuracy while detecting zero buyers. That makes minority-class metrics essential.

**Q21. Explain precision versus recall in this project.**  
Precision asks how many flagged sessions really purchase. Recall asks how many actual purchase sessions we detect.

**Q22. Why optimize F1?**  
It balances positive-class precision and recall with a harmonic mean. It is a useful experimental objective, but it does not encode actual business costs.

**Q23. Does AUC 0.9340 mean 93.40% of predictions are correct?**  
No. It measures ranking across thresholds. The selected model's test accuracy is 88.28%.

**Q24. What does the confusion matrix say?**  
The model correctly finds 303 buyers and 1,852 non-buyers, falsely flags 207 non-buyers, and misses 79 buyers.

**Q25. Which model has the highest test accuracy?**  
Baseline RF, at 90.33%. Its recall is only 54.71%, so highest accuracy does not mean it best meets the buyer-detection objective.

**Q26. Why choose tuned Random Forest?**  
It has strong F1 and ranking, higher recall than baseline RF, and a much smaller training/test gap than unrestricted forests. Its tiny F1 edge over balanced RF should not be overstated.

**Q27. Did tuning improve every score?**  
No. Balanced RF has slightly higher mean CV F1. Tuning mainly improves the balance of regularization, stability, test recall, and ROC-AUC in this experiment.

**Q28. How do you recognize overfitting?**  
Training performance is much better than validation/test performance. The baseline tree has training F1 of 1.0 and test F1 of 0.5835. Tuned RF reduces this gap through depth and leaf constraints.

**Q29. Why can test F1 exceed training F1 slightly?**  
Finite samples differ in difficulty. A small negative train–test gap can occur by chance and is not automatically evidence of leakage.

**Q30. How does class weighting help?**  
It increases the influence of minority examples during training. Here it improves buyer recall, often at a precision cost.

**Q31. Why might KNN struggle?**  
It relies on local distances in a mixed, encoded feature space with many dimensions and a majority of non-buyers. The experiment shows low buyer recall; it does not isolate a single cause.

**Q32. What is a hyperparameter?**  
A setting chosen outside model fitting, such as maximum tree depth, number of neighbors, or LR regularization strength. CV searches compare candidate settings.

### Figures, statistics, and extensions

**Q33. What is the strongest feature?**  
PageValues, supported by correlations and the large F1 decrease when it is shuffled. This means predictive dependence, not a causal effect.

**Q34. Could PageValues leak information?**  
Possibly, depending on how and when it was computed. Its strong performance alone neither proves nor rules out leakage. A real-time use case needs a feature-timing audit.

**Q35. What happens without PageValues?**  
RF test F1 falls to 0.4157 and ROC-AUC to 0.7836. Product browsing duration, exit rates, and month still carry useful signal.

**Q36. Why use both Pearson and Spearman?**  
Pearson measures linear association in original values; Spearman measures rank-based monotonic association. They offer complementary views for skewed variables.

**Q37. Does a small p-value mean a feature is important to the model?**  
Not necessarily. It indicates evidence against a statistical null under assumptions. Predictive usefulness also depends on effect size, redundancy, interactions, and the fitted model.

**Q38. Why combine rare categories for Chi-square?**  
Some contingency-table expected counts are too small for the chosen approximation rule. Grouping improves those counts. It is used for testing, not to merge levels in the main encoder.

**Q39. What does PCA do, and did it help?**  
It projects features onto orthogonal directions that capture variance. Full PCA reduces 74 columns to 28, but lowers RF F1 here and changes LR performance only slightly.

**Q40. Why can retaining 95% of variance still hurt prediction?**  
PCA ignores the target. A low-variance direction can still help distinguish buyers, and rotating features changes the structure available to tree splits.

**Q41. How was the 0.60 threshold chosen?**  
By maximizing F1 over a grid of cutoffs on training out-of-fold probabilities. It was not selected by maximizing test F1.

**Q42. Does the saved model automatically use 0.60?**  
No. The saved pipeline uses the classifier's default prediction rule. To use 0.60, explicitly compare purchase probabilities with 0.60.

**Q43. What does the learning curve tell you?**  
Validation performance changes little across the tested sizes, with a remaining training gap. More informative features or a changed model may help, but the plot cannot rule out gains from new data.

**Q44. Why keep all 17 features if 15 perform similarly?**  
The full schema keeps the main comparisons consistent. The reduced experiment demonstrates that dropping BounceRates and Region produces very similar performance, rather than establishing one mandatory feature set.

**Q45. Can feature importance be negative?**  
Permutation importance can be slightly negative when shuffling improves the measured score through noise or a harmful learned dependency. It is a score difference, not a negative probability.

### Limitations and practical use

**Q46. Is this ready for real-time deployment?**  
The repository demonstrates offline modeling and saving a pipeline. Real-time deployment still needs prediction-time features, validation on new traffic, schema handling, calibration assessment, and monitoring.

**Q47. Can you claim the model increases sales?**  
No. We measure purchase prediction. An intervention experiment would be needed to establish increased sales or profit.

**Q48. What would you improve first?**  
Define the exact prediction moment, confirm which features exist then, and evaluate on new or time-separated data before expanding model complexity.

**Q49. What are the most important limitations to admit?**  
Dependence on PageValues, session-level historical data, exploratory reuse of the test set, non-nested tuning estimates, and no demonstrated deployment or causal impact.

**Q50. What is the final conclusion?**  
Session activity and context predict purchase outcomes on this dataset. Weighted and regularized Random Forest provides a strong result, while ablation shows that much of its strength depends on PageValues. Behavioral prediction remains possible but is substantially weaker without that feature.

## 14. Suggested discussion order and memory sheet

For a short presentation: explain the problem and target; describe the rows and imbalance; walk through preprocessing and the split; compare model families; explain the confusion matrix; show feature importance and the no-PageValues experiment; finish with limitations.

Keep these numbers ready:

| Item | Value |
|---|---|
| Clean dataset | 12,205 sessions; 17 predictors |
| Purchase share | 15.63% |
| Train / test | 9,764 / 2,441 |
| Cross-validation | Five stratified folds |
| Selected model | Tuned Random Forest |
| Test F1 / ROC-AUC | 0.6794 / 0.9340 |
| Precision / recall | 0.5941 / 0.7932 |
| TP / TN / FP / FN | 303 / 1,852 / 207 / 79 |
| Strongest input | PageValues |
| RF AUC without PageValues | 0.7836 |
| Optional decision cutoff | 0.60, applied explicitly to probabilities |

Avoid saying “93.4% accuracy,” “PCA preserves 95% accuracy,” “correlation proves causation,” “all experiments used five-fold feature importance,” or “the saved model already uses threshold 0.60.” The precise distinctions above are part of understanding the project.

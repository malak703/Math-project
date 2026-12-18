# Online Shopping Purchase Intention - Visual Report

Course: AID 311 | Salma Medhat Ismail Hammouda (320240082), Malak Mohamed Fawzy (320240101)

## The question

Can browsing activity tell us whether an online shopping session ends in a purchase? This is supervised binary classification: past sessions have a known yes/no outcome, and the model learns to predict that outcome for another session.

## Dataset

We used the Online Shoppers Purchasing Intention dataset (UCI 468; also mirrored on Kaggle). Each row is one session. The raw file has 12,330 rows, 17 predictors and one target, Revenue. We removed 125 exact duplicate rows, leaving 12,205 sessions. Of these, 1,908 (15.63%) ended in a purchase. Revenue is a Boolean purchase indicator, not a money amount.

## Inputs and classification

Ten numeric inputs describe page counts, browsing durations, BounceRates, ExitRates, PageValues and SpecialDay. Seven categorical inputs describe Month, VisitorType, Weekend, OperatingSystems, Browser, Region and TrafficType. The target is Revenue=False (no purchase) or Revenue=True (purchase). Coded categories are treated as categories, not numeric distances.

## Flow in simple words

1. Inspect the CSV for missing values, unusual values and duplicates. 2. Remove exact duplicates and describe the sessions. 3. Draw charts to understand the target and predictors. 4. Split sessions 80/20 with the same purchase proportion in each part. 5. Fit preprocessing only on training data. 6. Compare baseline classifiers with five-fold cross-validation. 7. Handle class imbalance and tune models. 8. Evaluate on held-out test data. 9. Examine errors, thresholds, feature importance and PCA.

## How to read the charts

The charts below follow the lecture: bars, a histogram, box plots, a scatter plot, heat maps, repeated panels and PCA. Model evaluation charts follow those descriptive views. Figure numbers below give the reading order, independent of older file prefixes.

## Main functions

| Function | What it does |
|---|---|
| `data_quality_summary` | Checks missing values, duplicates, ranges and unusual values. |
| `build_preprocessor` | Fills gaps, scales numbers and encodes categories. |
| `evaluate_models_cv` | Compares models across five stratified training folds. |
| `evaluate_on_test` | Calculates the final metrics on unseen test sessions. |
| `plot_feature_importance` | Shows which inputs most affect the selected model. |
| `train_test_split / Pipeline` | Makes the holdout and keeps preprocessing inside training. |
| `RandomizedSearchCV / GridSearchCV` | Searches model settings using training folds. |
| `PCA` | Checks whether fewer input dimensions help. |

## Models and results

| Model | Role | Result |
|---|---|---|
| Dummy majority | Always predicts no purchase | F1 0.0000; accuracy 0.8435 |
| Logistic Regression | Linear probability baseline | Tuned test F1 0.6372 |
| Decision Tree | Single tree baseline | Test F1 0.5835 |
| KNN (k=5) | Nearby sessions vote | Test F1 0.4909 |
| Random Forest | Many trees vote | Tuned test F1 0.6794 |

The tuned Random Forest is our selected model: test F1=0.6794, recall=0.7932 and ROC-AUC=0.9340 at cutoff 0.50. F1 combines precision and recall for the purchase class. The dummy model gets 84.35% accuracy by predicting no purchases, but it finds none of the buyers.

## Figures in lecture and project sequence

### Figure 1. Category bars

![1. Category bars](figures/01_eda_target_and_categoricals.png)

- **What it does:** Compare how many sessions belong to each category, or what share of a category purchased.
- **What ours shows:** The first bars show many more no-purchase sessions than purchase sessions: only 15.63% purchased. The other bars show the purchase percentage within each month, visitor type and weekend group.
- **How to read it:** Look at the label below each bar, then its height on the vertical scale. For conversion-rate panels, a taller bar means a larger fraction purchased, not necessarily more total buyers.
- **Conclusion:** Purchases are uncommon, and the observed purchase rate changes by month and visitor type.

### Figure 2. Histogram

![2. Histogram](figures/lecture_histogram.png)

- **What it does:** Count how many sessions fall within each range of one numeric measurement. A histogram reveals where values cluster and whether a few values are much larger.
- **What ours shows:** Here the measurement is time spent on product pages. The tall bars toward the lower end mean many sessions have relatively short browsing times; the thinner bars farther right mean fewer sessions browse for a long time.
- **How to read it:** The horizontal axis is log(1 + duration), which spreads out smaller times and squeezes very large times. The vertical axis counts sessions; a tall bar means many sessions fall in that time range.
- **Conclusion:** Product browsing time is unevenly distributed, so a single average hides the common short sessions and the long tail.

### Figure 3. Box plots and small multiples

![3. Box plots and small multiples](figures/02_eda_numeric_boxplots.png)

- **What it does:** Summarize a numeric distribution for two groups using the median, middle half of values and unusual values.
- **What ours shows:** Each panel compares sessions that did and did not buy. The PageValues box for buyers sits higher than the one for non-buyers, while buyers generally have lower ExitRates and BounceRates.
- **How to read it:** In each panel, compare the center line inside the two boxes first; that line is the median. Then compare box height for spread and dots beyond the whiskers for unusual sessions. Read each panel on its own scale.
- **Conclusion:** Several browsing measures separate the groups, especially PageValues, although their values still overlap.

### Figure 4. Scatter plot

![4. Scatter plot](figures/lecture_scatter.png)

- **What it does:** Place one dot per session to see whether two numeric measures rise together, fall together or have no clear pattern.
- **What ours shows:** The horizontal position gives the number of product pages visited; the vertical position gives time spent on those pages. Many dots rise toward the right, although sessions with the same page count can have different durations.
- **How to read it:** Follow the overall cloud of dots from left to right. An upward cloud means larger page counts tend to go with longer browsing; isolated dots reveal unusual sessions.
- **Conclusion:** Product-page count and duration carry related information, but one does not fully determine the other.

### Figure 5. Pearson correlation heat map

![5. Pearson correlation heat map](figures/03_eda_pearson_heatmap.png)

- **What it does:** Put pairwise correlation values in a colored grid so many linear relationships can be compared at once.
- **What ours shows:** The PageValues-Revenue cell is positive (r=0.4919): sessions with larger PageValues more often purchased. BounceRates and ExitRates also have a very strong positive relationship with each other (r=0.9021).
- **How to read it:** Find one variable on a row and another on a column, then read their crossing cell. Positive values mean they tend to rise together; negative values mean one tends to fall as the other rises; values near zero show little linear pattern.
- **Conclusion:** PageValues is a strong purchase signal, and BounceRates and ExitRates contain similar information.

### Figure 6. Spearman correlation heat map

![6. Spearman correlation heat map](figures/10_spearman_correlation_heatmap.png)

- **What it does:** Show rank-based relationships in a colored grid; this is useful when measurements are skewed or have extreme values.
- **What ours shows:** PageValues still has the strongest positive relationship with Revenue (rho=0.6257). ExitRates is negative (rho=-0.2510), meaning higher exit rates tend to appear in non-purchase sessions.
- **How to read it:** Read each crossing cell as in Figure 5, then compare its sign and strength with the Pearson version. Spearman looks at ordering rather than exact distance between values.
- **Conclusion:** The main purchase signals remain visible even when extreme values have less influence.

### Figure 7. PCA two-dimensional scatter

![7. PCA two-dimensional scatter](figures/lecture_pca_scatter.png)

- **What it does:** Turn many input columns into two summary directions so all sessions can be plotted as points.
- **What ours shows:** Blue and orange points represent no-purchase and purchase sessions. The two colors overlap substantially rather than forming two separate islands.
- **How to read it:** Each dot is one session. Its position comes from PC1 and PC2, not from two original columns; the axis percentages tell how much input variation those directions capture.
- **Conclusion:** A two-dimensional PCA picture alone cannot clearly separate buyers from non-buyers.

### Figure 8. PCA explained variance

![8. PCA explained variance](figures/15_pca_explained_variance.png)

- **What it does:** Show how much total input variation is retained as more PCA components are added.
- **What ours shows:** The line rises quickly and then flattens. It reaches 95.42% of training variance at 28 components, compared with the original 74 encoded columns.
- **How to read it:** Choose a component count on the horizontal axis and read the retained variance on the vertical axis. The 95% point shows a possible compression level.
- **Conclusion:** Fewer components preserve much of the input variation, but this compression slightly lowered Random Forest F1.

### Figure 9. Baseline model comparison

![9. Baseline model comparison](figures/04_baseline_cv_comparison.png)

- **What it does:** Compare how well different classifiers identify purchases during training cross-validation.
- **What ours shows:** The Random Forest baseline has the highest baseline F1, while the dummy model has F1=0 because it predicts no purchases at all.
- **How to read it:** Compare bars for the same metric across models; higher F1 means a better balance of catching buyers and avoiding false alarms. These are training-fold results, not final test results.
- **Conclusion:** Random Forest is the strongest starting model; accuracy alone would hide the dummy model failure.

### Figure 10. Class-balance comparison

![10. Class-balance comparison](figures/05_imbalance_cv_comparison.png)

- **What it does:** Compare each model before and after giving more weight to the rare purchase class.
- **What ours shows:** For Random Forest, recall rises from 0.5164 to 0.7182. That means the balanced version finds a larger share of sessions that actually purchased.
- **How to read it:** Compare each baseline bar with its balanced partner. Recall measures the fraction of real buyers found; F1 also accounts for false alarms.
- **Conclusion:** Class weighting helps the model notice more buyers, so we considered it during tuning.

### Figure 11. Confusion-matrix small multiples

![11. Confusion-matrix small multiples](figures/11_all_models_confusion_matrices.png)

- **What it does:** Count the four possible prediction outcomes: correct no-purchase, correct purchase, false alarm and missed purchase.
- **What ours shows:** In the bottom-right tuned Random Forest panel, the cells read 1,852 (actual No, predicted No), 207 (actual No, predicted Yes), 79 (actual Yes, predicted No) and 303 (actual Yes, predicted Yes). These add to 2,441 test sessions.
- **How to read it:** Rows show what really happened; columns show the prediction. The top-right 207 are non-buyers incorrectly called buyers; the bottom-left 79 are buyers incorrectly called non-buyers.
- **Conclusion:** If a store sends a paid coupon or uses staff time for every session predicted as a buyer, it would also spend resources on those 207 non-buyers. The 79 missed buyers would not receive that action.

### Figure 12. Best-model evaluation

![12. Best-model evaluation](figures/08_best_model_test_evaluation.png)

- **What it does:** Combine one model’s error counts with curves that evaluate its ranking over many probability cutoffs.
- **What ours shows:** The tuned Random Forest has ROC-AUC=0.9340 and average precision=0.7516. Its confusion matrix shows the actual counts at the selected 0.50 cutoff.
- **How to read it:** The matrix is one cutoff; the ROC and precision-recall lines sweep through many cutoffs. A curve nearer the upper-left or upper-right favorable region means better separation, depending on the panel axes.
- **Conclusion:** The model ranks purchase sessions well, while the matrix shows the concrete errors at the chosen cutoff.

### Figure 13. Threshold trade-off

![13. Threshold trade-off](figures/14_threshold_analysis.png)

- **What it does:** Show how changing the probability cutoff changes precision, recall and F1.
- **What ours shows:** At the default cutoff 0.50 the model finds more buyers. Training-fold analysis suggests 0.60 for F1; on the test set this gives precision 0.6393 and recall 0.7330.
- **How to read it:** Move right on the horizontal axis to require a higher predicted probability before saying purchase. Watch precision rise and recall fall, then see where the F1 line is highest.
- **Conclusion:** The cutoff should reflect whether false alarms or missed buyers are more costly.

### Figure 14. Learning curve

![14. Learning curve](figures/12_best_model_learning_curve.png)

- **What it does:** Show whether the model improves as it is trained on more sessions.
- **What ours shows:** The training F1 line stays above the validation line. Near the largest sample sizes, validation F1 is roughly 0.665-0.675 and changes only a little.
- **How to read it:** The horizontal axis is training-set size. Compare the two F1 lines at each size: a large gap suggests the model fits training data better than unseen folds.
- **Conclusion:** Adding more rows by itself may give limited improvement without better features or modeling choices.

### Figure 15. Feature importance

![15. Feature importance](figures/09_feature_importance.png)

- **What it does:** Rank inputs by how much the trained model appears to use them.
- **What ours shows:** PageValues is the clear leader. When its test values are shuffled, F1 drops by about 0.4461, much more than for the other inputs.
- **How to read it:** Look at the longest bars first. The left panel uses tree split importance; the right panel measures the F1 loss after shuffling an input, which more directly reflects prediction impact.
- **Conclusion:** Our selected model depends heavily on PageValues, so its availability at prediction time matters.

### Figure 16. Importance without PageValues

![16. Importance without PageValues](figures/16_no_pagevalues_importance.png)

- **What it does:** Repeat the input ranking after training a model without PageValues.
- **What ours shows:** ProductRelated_Duration, ExitRates, Month and ProductRelated now carry the most predictive information. The model still has ROC-AUC=0.7836, but its F1 is only 0.4157.
- **How to read it:** Each bar shows how much test F1 falls if that input is shuffled. Compare this ranking with Figure 15 to see what the model uses when PageValues is unavailable.
- **Conclusion:** Browsing behavior still provides signal, but removing PageValues substantially weakens purchase detection.

## Limits and sources

The rows have no exact timestamps, so a time-ordered validation was unavailable. PageValues may be unavailable before a session ends; the no-PageValues experiment measures this concern. The lecture supplied chart-choice guidance, not project results. Results and original charts come from project.ipynb and tables/*.csv. Dataset: UCI Online Shoppers Purchasing Intention Dataset (ID 468). Lecture: AID311_Lecture11_Data_Visualization.pdf.

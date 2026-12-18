"""Build the lecture-ordered project report from saved experiment results."""
from pathlib import Path
import textwrap

import fitz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
FIG = ROOT / 'figures'
data = pd.read_csv(ROOT / 'online_shoppers_intention.csv').drop_duplicates()

# Three descriptive views used in the lecture but absent from the original gallery.
plt.figure(figsize=(8, 4.5))
plt.hist(np.log1p(data['ProductRelated_Duration']), bins=35, color='#286f8e', edgecolor='white')
plt.xlabel('log(1 + product page duration)')
plt.ylabel('Sessions')
plt.title('Most sessions have short product browsing time')
plt.tight_layout(); plt.savefig(FIG / 'lecture_histogram.png', dpi=180); plt.close()

sample = data.sample(n=min(2500, len(data)), random_state=42)
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, color in [(False, '#286f8e'), (True, '#d68131')]:
    part = sample[sample['Revenue'] == label]
    ax.scatter(part['ProductRelated'], part['ProductRelated_Duration'], s=10,
               alpha=.35, color=color, label='Purchase' if label else 'No purchase')
ax.set_xlim(0, 250); ax.set_ylim(0, 12000)
ax.set_xlabel('Product pages visited (count)'); ax.set_ylabel('Product page duration')
ax.set_title('More product pages generally mean longer browsing')
ax.legend(); fig.tight_layout(); fig.savefig(FIG / 'lecture_scatter.png', dpi=180); plt.close(fig)

numeric = ['Administrative', 'Administrative_Duration', 'Informational',
           'Informational_Duration', 'ProductRelated', 'ProductRelated_Duration',
           'BounceRates', 'ExitRates', 'PageValues', 'SpecialDay']
categorical = ['Month', 'VisitorType', 'Weekend', 'OperatingSystems',
               'Browser', 'Region', 'TrafficType']
prep = ColumnTransformer([('num', StandardScaler(), numeric),
                          ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical)])
X = prep.fit_transform(data[numeric + categorical].astype({c: str for c in categorical}))
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X)
fig, ax = plt.subplots(figsize=(8, 4.5))
for label, color in [(False, '#286f8e'), (True, '#d68131')]:
    m = data['Revenue'].to_numpy() == label
    ax.scatter(coords[m, 0], coords[m, 1], s=3, alpha=.2, color=color,
               label='Purchase' if label else 'No purchase')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
ax.set_title('Two-dimensional PCA view of browsing sessions')
ax.legend(markerscale=3); fig.tight_layout(); fig.savefig(FIG / 'lecture_pca_scatter.png', dpi=180); plt.close(fig)

intro = [
('The question', 'Can browsing activity tell us whether an online shopping session ends in a purchase? This is supervised binary classification: past sessions have a known yes/no outcome, and the model learns to predict that outcome for another session.'),
('Dataset', 'We used the Online Shoppers Purchasing Intention dataset (UCI 468; also mirrored on Kaggle). Each row is one session. The raw file has 12,330 rows, 17 predictors and one target, Revenue. We removed 125 exact duplicate rows, leaving 12,205 sessions. Of these, 1,908 (15.63%) ended in a purchase. Revenue is a Boolean purchase indicator, not a money amount.'),
('Inputs and classification', 'Ten numeric inputs describe page counts, browsing durations, BounceRates, ExitRates, PageValues and SpecialDay. Seven categorical inputs describe Month, VisitorType, Weekend, OperatingSystems, Browser, Region and TrafficType. The target is Revenue=False (no purchase) or Revenue=True (purchase). Coded categories are treated as categories, not numeric distances.'),
('Flow in simple words', '1. Inspect the CSV for missing values, unusual values and duplicates. 2. Remove exact duplicates and describe the sessions. 3. Draw charts to understand the target and predictors. 4. Split sessions 80/20 with the same purchase proportion in each part. 5. Fit preprocessing only on training data. 6. Compare baseline classifiers with five-fold cross-validation. 7. Handle class imbalance and tune models. 8. Evaluate on held-out test data. 9. Examine errors, thresholds, feature importance and PCA.'),
('How to read the charts', 'The charts below follow the lecture: bars, a histogram, box plots, a scatter plot, heat maps, repeated panels and PCA. Model evaluation charts follow those descriptive views. Figure numbers below give the reading order, independent of older file prefixes.'),
]

functions = [
('data_quality_summary', 'Checks missing values, duplicates, ranges and unusual values.'),
('build_preprocessor', 'Fills gaps, scales numbers and encodes categories.'),
('evaluate_models_cv', 'Compares models across five stratified training folds.'),
('evaluate_on_test', 'Calculates the final metrics on unseen test sessions.'),
('plot_feature_importance', 'Shows which inputs most affect the selected model.'),
('train_test_split / Pipeline', 'Makes the holdout and keeps preprocessing inside training.'),
('RandomizedSearchCV / GridSearchCV', 'Searches model settings using training folds.'),
('PCA', 'Checks whether fewer input dimensions help.'),
]
models = [
('Dummy majority', 'Always predicts no purchase', 'F1 0.0000; accuracy 0.8435'),
('Logistic Regression', 'Linear probability baseline', 'Tuned test F1 0.6372'),
('Decision Tree', 'Single tree baseline', 'Test F1 0.5835'),
('KNN (k=5)', 'Nearby sessions vote', 'Test F1 0.4909'),
('Random Forest', 'Many trees vote', 'Tuned test F1 0.6794'),
]

charts = [
('1. Category bars', '01_eda_target_and_categoricals.png', 'Bar charts normally compare amounts or rates across categories. We show the number of purchase and non-purchase sessions, then conversion rates by month, visitor type and weekend. Purchases are only 15.63%; November has a higher observed conversion rate than May. These are associations in this dataset.'),
('2. Histogram', 'lecture_histogram.png', 'A histogram normally shows the shape, spread and skew of one numeric variable. Here product-page duration has many short sessions and a long right tail. This explains why a mean alone is incomplete and why some later plots use a transformed axis.'),
('3. Box plots and small multiples', '02_eda_numeric_boxplots.png', 'A box plot normally compares medians, quartiles and unusual values. Repeated panels (small multiples) apply the same design to several variables. Buyers tend to have higher PageValues and product browsing, and lower exit and bounce rates. The log1p display helps show skewed measures; it does not change the raw training data.'),
('4. Scatter plot', 'lecture_scatter.png', 'A scatter plot normally shows the direction, shape and outliers in the relationship between two numeric variables. Each dot here is a sampled session. Sessions with more product pages generally spend longer on product pages, though the spread is wide. The axes are clipped for readability; the model uses the full data.'),
('5. Pearson correlation heat map', '03_eda_pearson_heatmap.png', 'A correlation heat map normally summarizes many pairwise numeric relationships in one grid. Pearson measures linear association. PageValues has the strongest positive Pearson relationship with purchase (r=0.4919); BounceRates and ExitRates are strongly related to each other (r=0.9021). Colour is a quick guide; the cell values give the precise comparison.'),
('6. Spearman correlation heat map', '10_spearman_correlation_heatmap.png', 'Spearman heat maps normally show rank-based monotonic relationships and are useful with skew and outliers. PageValues still leads for purchase (rho=0.6257), while ExitRates is negative (rho=-0.2510). Comparing Figures 5 and 6 shows which findings survive a change in correlation measure.'),
('7. PCA two-dimensional scatter', 'lecture_pca_scatter.png', 'A PCA scatter normally projects many input columns onto two axes of maximum variance. Here each point is a session, coloured by actual purchase outcome. The axis labels say how much input variance each component captures. Overlap means the first two components do not cleanly separate buyers and non-buyers; PCA is an unsupervised view, not proof of model performance.'),
('8. PCA explained variance', '15_pca_explained_variance.png', 'A cumulative explained-variance line normally helps choose how many PCA components to keep. In the project, 28 of 74 encoded components retain 95.42% of training-set variance. Compression slightly reduced tuned Random Forest test F1 from 0.6794 to 0.6667, so the original features were kept.'),
('9. Baseline model comparison', '04_baseline_cv_comparison.png', 'Grouped bars normally compare metrics across named options. Here five-fold training cross-validation shows the default Random Forest ahead of the dummy, Logistic Regression, Decision Tree and KNN baselines. The dummy F1 of zero shows the class imbalance problem.'),
('10. Class-balance comparison', '05_imbalance_cv_comparison.png', 'Paired bars normally show before-and-after values. Balanced class weights improved Random Forest CV recall from 0.5164 to 0.7182 and CV F1 from 0.6187 to 0.6784. This matters because purchases are the minority class.'),
('11. Confusion-matrix small multiples', '11_all_models_confusion_matrices.png', 'A confusion matrix normally counts correct and incorrect predictions of each class. Repeating the same matrix for all models makes the trade-offs visible. For the tuned Random Forest on 2,441 test sessions: 1,852 true negatives, 303 true positives, 207 false positives and 79 false negatives.'),
('12. Best-model evaluation', '08_best_model_test_evaluation.png', 'This panel combines a confusion matrix, ROC curve and precision-recall curve. ROC shows true-positive rate against false-positive rate over thresholds; precision-recall focuses on the rare purchase class. Tuned Random Forest has ROC-AUC 0.9340 and average precision 0.7516.'),
('13. Threshold trade-off', '14_threshold_analysis.png', 'Line plots normally show how a quantity changes across an ordered x-axis. Here the x-axis is the decision cutoff, not time. Five-fold out-of-fold training probabilities suggested 0.60 for F1. On test data, this raises precision to 0.6393 and lowers recall to 0.7330; a store chooses a cutoff based on the cost of each error.'),
('14. Learning curve', '12_best_model_learning_curve.png', 'A learning curve normally compares training and validation performance as training size grows. The validation F1 stays near 0.665-0.675 while training F1 is higher. This suggests more rows alone may offer limited improvement under the current feature set.'),
('15. Feature importance', '09_feature_importance.png', 'Importance bars normally rank which inputs the model uses. The left panel is tree Gini importance; the right is test-set permutation F1 drop. PageValues dominates permutation importance (0.4461). Importance is predictive association, not evidence that changing a feature will cause a purchase.'),
('16. Importance without PageValues', '16_no_pagevalues_importance.png', 'This bar chart repeats permutation importance after removing PageValues. ProductRelated_Duration, ExitRates, Month and ProductRelated become leading predictors. The no-PageValues model still reaches ROC-AUC 0.7836, but F1 falls to 0.4157; PageValues availability at prediction time is therefore an important limitation.'),
]

# Each retained figure has a distinct question and a result visible in the saved data.
chart_notes = [
('Compare how many sessions belong to each category, or what share of a category purchased.', 'The first bars show many more no-purchase sessions than purchase sessions: only 15.63% purchased. The other bars show the purchase percentage within each month, visitor type and weekend group.', 'Look at the label below each bar, then its height on the vertical scale. For conversion-rate panels, a taller bar means a larger fraction purchased, not necessarily more total buyers.', 'Purchases are uncommon, and the observed purchase rate changes by month and visitor type.'),
('Count how many sessions fall within each range of one numeric measurement. A histogram reveals where values cluster and whether a few values are much larger.', 'Here the measurement is time spent on product pages. The tall bars toward the lower end mean many sessions have relatively short browsing times; the thinner bars farther right mean fewer sessions browse for a long time.', 'The horizontal axis is log(1 + duration), which spreads out smaller times and squeezes very large times. The vertical axis counts sessions; a tall bar means many sessions fall in that time range.', 'Product browsing time is unevenly distributed, so a single average hides the common short sessions and the long tail.'),
('Summarize a numeric distribution for two groups using the median, middle half of values and unusual values.', 'Each panel compares sessions that did and did not buy. The PageValues box for buyers sits higher than the one for non-buyers, while buyers generally have lower ExitRates and BounceRates.', 'In each panel, compare the center line inside the two boxes first; that line is the median. Then compare box height for spread and dots beyond the whiskers for unusual sessions. Read each panel on its own scale.', 'Several browsing measures separate the groups, especially PageValues, although their values still overlap.'),
('Place one dot per session to see whether two numeric measures rise together, fall together or have no clear pattern.', 'The horizontal position gives the number of product pages visited; the vertical position gives time spent on those pages. Many dots rise toward the right, although sessions with the same page count can have different durations.', 'Follow the overall cloud of dots from left to right. An upward cloud means larger page counts tend to go with longer browsing; isolated dots reveal unusual sessions.', 'Product-page count and duration carry related information, but one does not fully determine the other.'),
('Put pairwise correlation values in a colored grid so many linear relationships can be compared at once.', 'The PageValues-Revenue cell is positive (r=0.4919): sessions with larger PageValues more often purchased. BounceRates and ExitRates also have a very strong positive relationship with each other (r=0.9021).', 'Find one variable on a row and another on a column, then read their crossing cell. Positive values mean they tend to rise together; negative values mean one tends to fall as the other rises; values near zero show little linear pattern.', 'PageValues is a strong purchase signal, and BounceRates and ExitRates contain similar information.'),
('Show rank-based relationships in a colored grid; this is useful when measurements are skewed or have extreme values.', 'PageValues still has the strongest positive relationship with Revenue (rho=0.6257). ExitRates is negative (rho=-0.2510), meaning higher exit rates tend to appear in non-purchase sessions.', 'Read each crossing cell as in Figure 5, then compare its sign and strength with the Pearson version. Spearman looks at ordering rather than exact distance between values.', 'The main purchase signals remain visible even when extreme values have less influence.'),
('Turn many input columns into two summary directions so all sessions can be plotted as points.', 'Blue and orange points represent no-purchase and purchase sessions. The two colors overlap substantially rather than forming two separate islands.', 'Each dot is one session. Its position comes from PC1 and PC2, not from two original columns; the axis percentages tell how much input variation those directions capture.', 'A two-dimensional PCA picture alone cannot clearly separate buyers from non-buyers.'),
('Show how much total input variation is retained as more PCA components are added.', 'The line rises quickly and then flattens. It reaches 95.42% of training variance at 28 components, compared with the original 74 encoded columns.', 'Choose a component count on the horizontal axis and read the retained variance on the vertical axis. The 95% point shows a possible compression level.', 'Fewer components preserve much of the input variation, but this compression slightly lowered Random Forest F1.'),
('Compare how well different classifiers identify purchases during training cross-validation.', 'The Random Forest baseline has the highest baseline F1, while the dummy model has F1=0 because it predicts no purchases at all.', 'Compare bars for the same metric across models; higher F1 means a better balance of catching buyers and avoiding false alarms. These are training-fold results, not final test results.', 'Random Forest is the strongest starting model; accuracy alone would hide the dummy model failure.'),
('Compare each model before and after giving more weight to the rare purchase class.', 'For Random Forest, recall rises from 0.5164 to 0.7182. That means the balanced version finds a larger share of sessions that actually purchased.', 'Compare each baseline bar with its balanced partner. Recall measures the fraction of real buyers found; F1 also accounts for false alarms.', 'Class weighting helps the model notice more buyers, so we considered it during tuning.'),
('Count the four possible prediction outcomes: correct no-purchase, correct purchase, false alarm and missed purchase.', 'In the bottom-right tuned Random Forest panel, the cells read 1,852 (actual No, predicted No), 207 (actual No, predicted Yes), 79 (actual Yes, predicted No) and 303 (actual Yes, predicted Yes). These add to 2,441 test sessions.', 'Rows show what really happened; columns show the prediction. The top-right 207 are non-buyers incorrectly called buyers; the bottom-left 79 are buyers incorrectly called non-buyers.', 'If a store sends a paid coupon or uses staff time for every session predicted as a buyer, it would also spend resources on those 207 non-buyers. The 79 missed buyers would not receive that action.'),
('Combine one model’s error counts with curves that evaluate its ranking over many probability cutoffs.', 'The tuned Random Forest has ROC-AUC=0.9340 and average precision=0.7516. Its confusion matrix shows the actual counts at the selected 0.50 cutoff.', 'The matrix is one cutoff; the ROC and precision-recall lines sweep through many cutoffs. A curve nearer the upper-left or upper-right favorable region means better separation, depending on the panel axes.', 'The model ranks purchase sessions well, while the matrix shows the concrete errors at the chosen cutoff.'),
('Show how changing the probability cutoff changes precision, recall and F1.', 'At the default cutoff 0.50 the model finds more buyers. Training-fold analysis suggests 0.60 for F1; on the test set this gives precision 0.6393 and recall 0.7330.', 'Move right on the horizontal axis to require a higher predicted probability before saying purchase. Watch precision rise and recall fall, then see where the F1 line is highest.', 'The cutoff should reflect whether false alarms or missed buyers are more costly.'),
('Show whether the model improves as it is trained on more sessions.', 'The training F1 line stays above the validation line. Near the largest sample sizes, validation F1 is roughly 0.665-0.675 and changes only a little.', 'The horizontal axis is training-set size. Compare the two F1 lines at each size: a large gap suggests the model fits training data better than unseen folds.', 'Adding more rows by itself may give limited improvement without better features or modeling choices.'),
('Rank inputs by how much the trained model appears to use them.', 'PageValues is the clear leader. When its test values are shuffled, F1 drops by about 0.4461, much more than for the other inputs.', 'Look at the longest bars first. The left panel uses tree split importance; the right panel measures the F1 loss after shuffling an input, which more directly reflects prediction impact.', 'Our selected model depends heavily on PageValues, so its availability at prediction time matters.'),
('Repeat the input ranking after training a model without PageValues.', 'ProductRelated_Duration, ExitRates, Month and ProductRelated now carry the most predictive information. The model still has ROC-AUC=0.7836, but its F1 is only 0.4157.', 'Each bar shows how much test F1 falls if that input is shuffled. Compare this ranking with Figure 15 to see what the model uses when PageValues is unavailable.', 'Browsing behavior still provides signal, but removing PageValues substantially weakens purchase detection.'),
]

md = ['# Online Shopping Purchase Intention - Visual Report', '', 'Course: AID 311 | Salma Medhat Ismail Hammouda (320240082), Malak Mohamed Fawzy (320240101)', '']
for title, body in intro:
    md += [f'## {title}', '', body, '']
md += ['## Main functions', '', '| Function | What it does |', '|---|---|']
md += [f'| `{name}` | {meaning} |' for name, meaning in functions]
md += ['', '## Models and results', '', '| Model | Role | Result |', '|---|---|---|']
md += [f'| {name} | {role} | {result} |' for name, role, result in models]
md += ['', 'The tuned Random Forest is our selected model: test F1=0.6794, recall=0.7932 and ROC-AUC=0.9340 at cutoff 0.50. F1 combines precision and recall for the purchase class. The dummy model gets 84.35% accuracy by predicting no purchases, but it finds none of the buyers.', '']
md += ['## Figures in lecture and project sequence', '']
for (title, file, _), (does, ours, read, conclude) in zip(charts, chart_notes):
    md += [f'### Figure {title}', '', f'![{title}](figures/{file})', '',
           f'- **What it does:** {does}', f'- **What ours shows:** {ours}',
           f'- **How to read it:** {read}', f'- **Conclusion:** {conclude}', '']
md += ['## Limits and sources', '', 'The rows have no exact timestamps, so a time-ordered validation was unavailable. PageValues may be unavailable before a session ends; the no-PageValues experiment measures this concern. The lecture supplied chart-choice guidance, not project results. Results and original charts come from project.ipynb and tables/*.csv. Dataset: UCI Online Shoppers Purchasing Intention Dataset (ID 468). Lecture: AID311_Lecture11_Data_Visualization.pdf.', '']
(ROOT / 'report.md').write_text('\n'.join(md), encoding='utf-8')

doc = fitz.open()
W,H = fitz.paper_size('a4')
def page():
    p=doc.new_page(width=W,height=H)
    p.draw_rect(fitz.Rect(0,0,W,55),color=None,fill=(.09,.24,.33))
    p.insert_text((40,34),'AID 311  |  Purchase Intention',fontsize=16,fontname='helv',color=(1,1,1))
    p.insert_text((40,H-25),f'{len(doc)}',fontsize=9,color=(.3,.3,.3))
    return p
def para(p,txt,y,size=10.5):
    linew=94 if size<=11 else 75
    for line in textwrap.wrap(txt,width=linew,break_long_words=False):
        p.insert_text((42,y),line,fontsize=size,fontname='helv',color=(.13,.17,.2)); y+=size*1.48
    return y+12
p=page(); y=88
y=para(p,'Online Shopping Purchase Intention',y,18)
y=para(p,'A simple explanation of the dataset, classification workflow and every chart',y,12)
y=para(p,'Salma Medhat Ismail Hammouda (320240082) | Malak Mohamed Fawzy (320240101)',y,9)
for title,body in intro:
    if y>H-125: p=page(); y=85
    p.insert_text((42,y),title,fontsize=13,fontname='hebo',color=(.09,.32,.43)); y+=22
    y=para(p,body,y)
p=page(); y=85
p.insert_text((42,y),'Main functions',fontsize=15,fontname='hebo',color=(.09,.32,.43)); y+=25
p.insert_text((45,y),'Function',fontsize=11,fontname='hebo'); p.insert_text((225,y),'What it does',fontsize=11,fontname='hebo'); y+=15
for name,meaning in functions:
    p.draw_rect(fitz.Rect(42,y-11,W-42,y+26),color=(.83,.87,.89),fill=(.96,.98,.99))
    p.insert_text((48,y+4),'- '+name,fontsize=9,fontname='hebo')
    # The explanation sits directly below the two-column heading.
    p.insert_text((225,y+4),meaning,fontsize=9)
    y+=38
y+=25
p.insert_text((42,y),'Models and results',fontsize=15,fontname='hebo',color=(.09,.32,.43)); y+=25
for name,role,result in models:
    p.insert_text((46,y),'- '+name,fontsize=10,fontname='hebo'); y+=14
    y=para(p,role+'; '+result+'.',y,9.5)
y=para(p,'Selected model: tuned Random Forest. Test F1=0.6794, recall=0.7932 and ROC-AUC=0.9340 at cutoff 0.50. F1 combines precision and recall for purchases; the dummy finds no buyers despite 84.35% accuracy.',y,10)
for (title,file,_),(does,ours,read,conclude) in zip(charts,chart_notes):
    p=page(); y=85
    p.insert_text((42,y),f'Figure {title}',fontsize=15,fontname='hebo',color=(.09,.32,.43)); y+=22
    img=fitz.Pixmap(str(FIG/file)); ratio=img.width/img.height
    maxw,maxh=W-84,385
    iw,ih=min(maxw,maxh*ratio),min(maxh,maxw/ratio)
    p.insert_image(fitz.Rect((W-iw)/2,y,(W+iw)/2,y+ih),filename=str(FIG/file))
    y+=ih+22
    for label,value in [('What it does',does),('What ours shows',ours),('How to read it',read),('Conclusion',conclude)]:
        p.insert_text((42,y),label+':',fontsize=10,fontname='hebo',color=(.09,.32,.43)); y+=15
        y=para(p,value,y,10)
p=page(); y=85
p.insert_text((42,y),'Limits and sources',fontsize=15,fontname='hebo',color=(.09,.32,.43)); y+=25
para(p,md[-2],y)
doc.save(str(ROOT/'report.pdf'),garbage=4,deflate=True)
print('Wrote report.md and report.pdf:',len(doc),'pages')

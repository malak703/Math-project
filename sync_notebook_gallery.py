"""Add the report's lecture-ordered figure index to the existing notebook."""
import json
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
path = root / 'project.ipynb'
nb = json.loads(subprocess.check_output(['git', 'show', 'HEAD:project.ipynb'], cwd=root).decode('utf-8'))
marker = '## Lecture-ordered visualization guide'
nb['cells'] = [c for c in nb['cells'] if marker not in ''.join(c.get('source', []))]
figures = [
('Category bars','01_eda_target_and_categoricals.png'),
('Histogram','lecture_histogram.png'),
('Box plots and small multiples','02_eda_numeric_boxplots.png'),
('Scatter plot','lecture_scatter.png'),
('Pearson correlation heat map','03_eda_pearson_heatmap.png'),
('Spearman correlation heat map','10_spearman_correlation_heatmap.png'),
('PCA scatter','lecture_pca_scatter.png'),
('PCA explained variance','15_pca_explained_variance.png'),
('Baseline comparison','04_baseline_cv_comparison.png'),
('Class balance comparison','05_imbalance_cv_comparison.png'),
('Confusion matrices','11_all_models_confusion_matrices.png'),
('Best-model evaluation','08_best_model_test_evaluation.png'),
('Threshold trade-off','14_threshold_analysis.png'),
('Learning curve','12_best_model_learning_curve.png'),
('Feature importance','09_feature_importance.png'),
('Importance without PageValues','16_no_pagevalues_importance.png'),
]
lines = [marker,'','Read the figures in this order to follow the lecture. Earlier cells keep the original computation order because later model charts depend on fitted models and saved results. The full plain-language explanation for every graph is in `report.md` and `report.pdf`.','']
for i,(name,file) in enumerate(figures,1):
    lines += [f'### {i}. {name}',f'![{name}](figures/{file})','']
nb['cells'].append({'cell_type':'markdown','metadata':{},'source':[s+'\n' for s in lines]})
path.write_text(json.dumps(nb,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('Added',len(figures),'figures to notebook guide')

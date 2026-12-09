# Machine learning assignment

Predicting urban infrastructure failure from 456 city blocks.

## Run

From the repository root, with Python 3.14 and Graphviz installed:

~~~sh
python -m pip install -r requirements.txt
python analysis.py
python figures.py
~~~

The analysis reuses the two CSV tables in `out/`. To repeat all 76 model settings and 12 feature-set comparisons, move those tables out of the folder before running. The notebook runs the grid separately and writes to `out_notebook/`.

## Data and rules

The target is `failure`. The split is stratified, with 364 training rows and 92 test rows (seed 42). Cleaning maps `sumer` to `summer` and `morni7ng` to `morning`. Values of `material_flexibility` above 60 are set to missing. Numeric imputation uses the training-fold median.

## Results

The L1 logistic regression (C = 1) had a mean validation ROC-AUC of 0.9644 across 30 folds. At a threshold of 0.5, it detected 31 of 34 failures and raised one false alarm. Test ROC-AUC was 0.9970.

- [Validation scores](out/grid_results.csv) and [feature-set comparisons](out/ablation.csv)
- [Test metrics and coefficients](out/numbers.json)
- Decision rules at [depth 3](out/tree_depth3.txt) and [depth 5](out/tree_depth5.txt)
- [Figures](figs/) and [A3 poster](poster.pdf)
- [Python notebook](analysis_notebook.ipynb) and [Orange workflow](Urban_failure_Orange_workflow.ows)

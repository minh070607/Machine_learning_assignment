# Predicting urban infrastructure failure

CSCU9M5 - Introduction to Machine Learning - Student 30065296

Of 456 monitored city blocks, 168 experienced an infrastructure failure. The aim was to identify which blocks should take priority for preventive inspection. L1 logistic regression gave the highest mean validation ROC-AUC (0.9644). On the 92 held-out blocks, it raised 32 warnings. **31 warnings corresponded to failures, one was a false alarm and three failures were missed.**

[View the poster](poster.pdf) - [Analysis notebook](analysis_notebook.ipynb) - [Orange workflow](Urban_failure_Orange_workflow.ows)

## Project methodology

Each row represents one city block observed over a fixed monitoring period. The target, `failure`, records whether a failure occurred during that period. The model assigns a risk score to each block. A maintenance team can use the score to order inspections and a threshold to decide how many blocks to flag.

| Sample | Blocks | Failures | No failure | Use |
|---|---:|---:|---:|---|
| Training | 364 | 134 | 230 | Screen predictors, tune models and compare warning thresholds |
| Held-out test | 92 | 34 | 58 | Evaluate the selected model on unseen blocks |

A stratified 80/20 split kept the proportion of failures close to 37% in both samples. Within the training set, each model fitted nine folds and scored the remaining fold. Each fold took a turn as the validation set. Repeating the ten-fold split three times gave 30 validation scores per configuration. All configurations used the same splits and random seed 42, so differences in their scores could be compared on the same blocks.

The selection metric was mean validation ROC-AUC. AUC measures how often a failed block ranks above a block without a failure, giving half credit for tied scores [1]. Ranking matters when inspection capacity changes. A team with ten inspection slots and one with fifty can use the same ranking. Accuracy alone would give a misleading baseline here. Predicting no failure for every block would be correct for 288 of 456 blocks (63.2%) and would miss every failure. [Methodology diagram](figs/Fig1_methodology_flow.png)

## Data understanding and preparation

| Group | Variables | Treatment |
|---|---|---|
| Structural | Material flexibility, structural mass ratio, infrastructure age, asset density | Four continuous numeric inputs |
| Environmental | Recent precipitation, moisture stress, inspection season | Two numeric inputs, including the rounded moisture measurement, and a four-level categorical input |
| Operational | Surface debris, vibration exposure | Two continuous numeric inputs |
| Inspection records | Inspection window, inspector ID | Tested as categories and excluded from the final model |
| Outcome | Failure | Binary target, with 1 for failure and 0 for no failure |

### Two unusual flexibility readings

The raw histogram shows two identical readings of 91.16. The other 454 lie between 24.92 and 40.45, with a gap of more than 50 units above the next highest value. Surface debris provided a second check. Among the 454 blocks, its correlation with flexibility was 0.972. The debris measurements for the two unusual blocks suggested flexibility values near 31.3 and 32.1. Both observations were treated as probable recording errors.

![Material flexibility before and after flagging the two readings of 91.16](figs/Fig2_histogram_material_flexibility.png)

The cleaning rule set flexibility above 60 to missing. This brought the number of missing numeric entries from 11 to 13. Median imputation kept all 456 blocks. Each training fold supplied the medians for its validation fold. When the final model was fitted on all 364 training blocks, its flexibility median was 31.94. Two spelling corrections merged `sumer` with `summer` and `morni7ng` with `morning`. Leaving either typo in place would have created a category represented by a single block.

The model encoded each season as a separate indicator. Assigning seasons the numbers 1 to 4 would impose an ordering and equal steps between seasons. Logistic regression and the neural network also standardised the numeric inputs, so a change of one training standard deviation had the same scale for age, density and debris. The decision tree kept the original units because its splits depend on the order of the measurements. Encoding, imputation and scaling were fitted inside each training fold.

### Which inspection variables contributed?

With the model settings held fixed at the best setting for each family, the analysis added inspection variables in stages. Each entry is mean validation ROC-AUC. [Feature comparison results](out/ablation.csv)

| Inputs | Logistic regression | Decision tree | Neural network |
|---|---:|---:|---:|
| Eight numeric measurements | 0.9280 | 0.8932 | 0.9254 |
| Add inspection season | 0.9644 | 0.9463 | 0.9631 |
| Add inspection window | 0.9642 | 0.9463 | 0.9619 |
| Add inspector ID as well | 0.9632 | 0.9422 | 0.9623 |

Season made the largest difference for all three models. For logistic regression, the gain was about 0.036 AUC, from 0.9280 to 0.9644. The training data help explain the gain. Failures occurred in 87 of 102 summer blocks and only 3 of 100 winter blocks. A chi-square test of season and failure gave 163.6 on three degrees of freedom (*p* < 0.001). Inspection window (*p* = 0.359) and inspector ID (*p* = 0.444) showed weaker associations. Neither gave a consistent validation gain once season was included. The final inputs were the eight numeric measurements and inspection season.

## Modelling and hyperparameter selection

The search covered 12 logistic regression settings, 28 decision tree settings and 36 neural network settings. With 30 validation folds per setting, the grid required 2,280 fits. The tables give mean validation ROC-AUC to three decimal places. Selection used the unrounded values, which matters wherever two settings display the same score. [All 76 configurations and fold statistics](out/grid_results.csv)

### Logistic regression - penalty and strength

Logistic regression combines the measurements into a weighted score and converts that score into a probability of failure. An L1 penalty can set individual weights to zero [4]. L2 shrinks weights towards zero and can retain several correlated predictors. The poster uses penalty strength `lambda`. The Python implementation uses its inverse, `C = 1 / lambda`. Moving right across this table increases the penalty. The solver was `liblinear` throughout.

| Penalty / lambda | 0.01 | 0.1 | 1 | 10 | 100 | 1000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equivalent C | 100 | 10 | 1 | 0.1 | 0.01 | 0.001 |
| L1 | 0.960 | 0.961 | 0.964 | 0.956 | 0.921 | 0.500 |
| L2 | 0.960 | 0.961 | 0.964 | 0.958 | 0.941 | 0.933 |

L1 with `lambda = 1` (`C = 1`) gave the best mean AUC, 0.9644. L2 at the same strength reached 0.9640. At the strongest L1 penalty, every feature coefficient fell to zero. All blocks received the same score, so the model lost its ability to rank failures and AUC fell to 0.500. At the weakest L1 penalty, AUC was 0.960. The middle setting retained the signals that mattered while dropping several redundant measurements.

### Decision tree - depth and leaf size

The tree split blocks into groups using Gini impurity, a measure of how mixed the two classes are within a group. Maximum depth limited the number of decisions along a path. Minimum leaf size set the fewest training blocks allowed to support a final risk estimate.

| Maximum depth / minimum leaf | 1 | 5 | 10 | 20 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0.909 | 0.910 | 0.911 | 0.915 |
| 3 | 0.931 | 0.941 | 0.945 | 0.939 |
| 4 | 0.913 | 0.931 | 0.946 | 0.943 |
| 5 | 0.861 | 0.927 | 0.946 | 0.940 |
| 6 | 0.861 | 0.929 | 0.942 | 0.940 |
| 8 | 0.858 | 0.924 | 0.942 | 0.940 |
| Unlimited | 0.864 | 0.924 | 0.942 | 0.940 |

Depth 5 with at least 10 blocks per leaf gave the highest tree AUC (0.9463). At the same depth, reducing the minimum leaf size to one dropped AUC to 0.861. An unlimited tree with single-block leaves reached 1.000 AUC on its training folds and only 0.864 on validation. It could separate the blocks it had seen, but the extra splits transferred poorly. A shallower example shows the kind of rule the tree learned. Its first split was at a surface debris reading of 9.49, followed on the lower-debris branch by inspection season. [Depth-three tree and decision rules](figs/Fig8_decision_tree_depth3.png)

### Neural network - hidden layers and weight penalty

Five networks used one hidden layer with 3, 5, 10, 20 or 50 units. A sixth used two layers with 10 units each. All used ReLU activation and the L-BFGS solver. The second parameter, `alpha`, controlled the L2 penalty on the weights. The six penalty values covered a wide enough range to compare a close fit to the training data with a more constrained fit.

| Hidden units / alpha | 0.0001 | 0.001 | 0.01 | 0.1 | 1 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 0.929 | 0.930 | 0.920 | 0.937 | 0.957 | 0.961 |
| 5 | 0.916 | 0.927 | 0.933 | 0.940 | 0.958 | 0.961 |
| 10 | 0.923 | 0.922 | 0.927 | 0.931 | 0.952 | 0.961 |
| 20 | 0.926 | 0.937 | 0.937 | 0.942 | 0.956 | 0.961 |
| 50 | 0.925 | 0.933 | 0.938 | 0.944 | 0.953 | 0.961 |
| (10, 10) | 0.929 | 0.932 | 0.935 | 0.930 | 0.951 | 0.963 |

For the two-layer network, increasing `alpha` from 0.0001 to 10 lowered training AUC from almost 1.000 to 0.9711 and raised validation AUC from 0.9292 to 0.9631. At `alpha = 10`, all five single-layer networks scored about 0.961. For these data, the choice of weight penalty mattered more than widening a single layer from 3 to 50 units.

### Final model selection

| Best setting in each family | Mean validation AUC | Fold SD | Mean F1 | Mean recall | Training AUC minus validation AUC |
|---|---:|---:|---:|---:|---:|
| Logistic regression - L1, C = 1 | **0.9644** | 0.0382 | 0.882 | 0.859 | 0.0072 |
| Decision tree - depth 5, minimum leaf 10 | 0.9463 | 0.0515 | 0.833 | 0.814 | 0.0336 |
| Neural network - layers (10, 10), alpha = 10 | 0.9631 | 0.0402 | 0.867 | 0.841 | 0.0080 |

L1 logistic regression led the neural network by just 0.0013 AUC. That small difference gives little grounds for expecting the same order on another sample. Logistic regression also had the highest validation recall, the smallest gap between training and validation AUC, and six non-zero coefficients that could be inspected for any individual warning [3]. It was refitted on all 364 training blocks. Fold SD describes how much the score varied across validation folds. The held-out test below gives a separate check on the choice.

## Held-out results and errors

The warning threshold was 0.50. Rows are actual outcomes and columns are the model's decisions.

| Actual outcome | No warning | Warning |
|---|---:|---:|
| No failure | 57 | 1 |
| Failure | 3 | 31 |

At that threshold, 88 of 92 decisions were correct (95.7% accuracy). Of the 32 blocks flagged, 31 failed (96.9% precision). Of the 34 actual failures, the model caught 31 (91.2% recall). F1, which combines precision and recall, was 0.939. For an inspection team, these counts mean one unnecessary visit and three failures with no warning.

Across all thresholds, test ROC-AUC was 0.997. Its 95% bootstrap interval was 0.989 to 1.000, from 2,000 resamples of the test predictions with each outcome class sampled separately. A high AUC can coexist with missed failures at 0.50. A block may rank above most blocks without a failure while still falling below the warning threshold. [Held-out ROC curve](figs/Fig5_ROC_curve.png)

## What drove the predictions?

### Surface debris and asset density carried more weight than age

| Predictor change | Multiplier on estimated failure odds |
|---|---:|
| Surface debris increases by one training standard deviation | 4.20 |
| Asset density increases by one training standard deviation | 3.02 |
| Infrastructure age increases by one training standard deviation | 1.18 |
| Summer inspection compared with autumn | 7.55 |

Each comparison holds the other inputs fixed. The multipliers apply to odds. For example, a block at 20% predicted risk has odds of 1 to 4. Multiplying those odds by 4.20 gives odds of 1.05 to 1, or about 51% predicted risk. This describes the model's estimate for a change in debris. The data do not establish what would happen if debris were removed.

L1 retained three numeric coefficients and three seasonal indicators. It reduced the other five numeric coefficients to zero. Material flexibility is a useful example. It tracked surface debris closely, so once the model had assigned weight to debris, flexibility contributed little extra information. [Final model coefficients and odds ratios](figs/Fig6_odds_ratios_final_model.png)

### A missed summer failure

The block on line 305 of `urbandata.csv` failed during a summer inspection. Starting with summer and average numeric inputs, the model assigned 78% risk. Substituting the block's older infrastructure raised the estimate to 82%. Its lower surface debris brought the estimate to 79%, and its low asset density brought it down to **46%**, below the 50% warning threshold. These are successive steps in the calculation for one inspection. They show how this particular block received a low enough score to miss a warning.

Two of the three missed test failures occurred in summer and one in autumn. All three had below-average asset density. Three cases are too few to justify changing the coefficient, but they identify a specific group to examine when more failures are recorded.

### Seasonal risk and detection gaps

The failure rate below uses all 456 blocks. Detection and false alarms use one out-of-fold prediction per **training** block at threshold 0.50. In this additional ten-fold pass, each block was scored by a model fitted on the other nine folds.

| Season | Failures / all blocks | Failure rate | Training failures caught | Training false alarms / blocks without failure |
|---|---:|---:|---:|---:|
| Winter | 3 / 115 | 2.6% | 2 / 3 | 0 / 97 |
| Spring | 11 / 85 | 12.9% | 6 / 11 | 6 / 54 |
| Autumn | 39 / 122 | 32.0% | 25 / 33 | 3 / 64 |
| Summer | 115 / 134 | 85.8% | 83 / 87 | 3 / 15 |

Summer accounted for 29% of blocks and 68% of failures. The model caught 95% of summer training failures, compared with 55% in spring. Winter recall was based on just three failures, so one different prediction would change it by 33 percentage points. The held-out set contained no winter or spring failures. Its high overall recall therefore gives no direct estimate of detection in those seasons. [Seasonal error analysis](figs/Fig7_errors_by_season.png)

## Choosing a maintenance threshold

Lowering the threshold sends more blocks for inspection. The operational question is how many extra inspections are warranted to catch an additional failure. The poster considers a missed failure costing five times as much as a false alarm. The table applies that assumption to the same 364 out-of-fold training predictions at each threshold. Cost is measured in false-alarm units.

| Warning threshold | Failures missed | False alarms | Inspections flagged | Estimated cost (5 x misses + false alarms) |
|---|---:|---:|---:|---:|
| 0.50 | 18 | 12 | 128 | 102 |
| 0.30 | 10 | 26 | 150 | 76 |
| 0.16 | 5 | 41 | 170 | 66 |

Moving from 0.50 to 0.16 caught 13 additional failures and added 29 false alarms. Together these account for 42 extra inspections. The estimated cost fell by 36 units, or **35%**. A team able to make only 150 visits among these 364 blocks could accommodate the 0.30 threshold. The 0.16 threshold would require another 20 visits. Actual staffing and the cost of service disruption determine which trade-off is practical. The 35% figure is an estimate on training predictions under the assumed costs. The held-out test used 0.50.

## Limitations and conclusion

The flexibility rule was informed by the full dataset, and predictor screening used all 364 training blocks before cross-validation. Selecting the highest mean from 76 configurations can also favour a configuration that happened to suit these folds [2]. The test set was kept out of model selection, but it contained only 34 failures. A random split of these blocks leaves performance in a different district or a later monitoring period untested.

For this sample, L1 logistic regression provides a practical inspection ranking. It detected 31 held-out failures with one false alarm, and its coefficients explain why an individual block moved up or down the list. Before setting an operational cutoff, the next check would be to apply the fitted model to another monitoring period, compare predicted risks with observed failure rates, and count misses by season. More spring and winter failures would make the seasonal comparison meaningful.

## Reproducing the results

The Python analysis uses scikit-learn [5]. Run it from the repository root with the pinned dependencies.

~~~sh
python -m pip install -r requirements.txt
python analysis.py
~~~

The script reads `urbandata.csv` beside `analysis.py` and writes results to `out/` in the working directory. It reuses the saved grid and feature comparison tables when present. To repeat every fit, start in an empty working directory and run the script using its full path. The notebook runs the analysis in stages. To regenerate the figures, install Graphviz and run `python figures.py` from the repository root. [Analysis script](analysis.py) - [Results and coefficients](out/numbers.json) - [Notebook](analysis_notebook.ipynb)

Open the Orange workflow [6] with `urbandata.csv` in the same folder. It compares the three highest-scoring configurations across the full Python grid - L1 logistic regression with C = 1 (0.9644), L2 logistic regression with C = 1 (0.9640), and the two-layer neural network with alpha = 10 (0.9631). Orange runs one ten-fold comparison and evaluates the L1 model on held-out data. The scores in this report come from the repeated Python evaluation. [Orange workflow](Urban_failure_Orange_workflow.ows)

## References

1. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27, 861-874. [Article](https://doi.org/10.1016/j.patrec.2005.10.010)
2. Cawley, G. C. and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079-2107. [Article](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf)
3. Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. [Article](https://doi.org/10.1038/s42256-019-0048-x)
4. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B*, 58, 267-288. [Article](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
5. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830. [Article](https://www.jmlr.org/papers/v12/pedregosa11a.html)
6. Demšar, J. et al. (2013). Orange: Data Mining Toolbox in Python. *Journal of Machine Learning Research*, 14, 2349-2353. [Article](https://jmlr.org/papers/v14/demsar13a.html)

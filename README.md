# Predicting Urban Infrastructure Failure: LR vs Decision Tree vs Neural Network

CSCU9M5 - Introduction to Machine Learning - Student 30065296

Unexpected infrastructure failures can disrupt essential urban services, including electricity, water supply and transport. With limited inspection and maintenance resources, identifying high-risk city blocks can help maintenance teams prioritise inspections and reduce the risk of service disruption.

This project compares logistic regression, decision tree and neural network classifiers to predict infrastructure failure based on structural characteristics, environmental stress and operational conditions. The dataset contains 456 monitored city blocks, of which 168 experienced failures (36.8%).

L1 logistic regression achieved the highest mean validation ROC-AUC (0.9644). **On the 92 held-out blocks, it detected 31 of 34 failures with only one false alarm.**

[Final A3 poster](poster.pdf) - [Analysis notebook](analysis_notebook.ipynb) - [Orange workflow](Urban_failure_Orange_workflow.ows)

## Project Methodology

Each row represents a city block monitored over a fixed period. The binary target, `failure`, indicates whether an infrastructure failure occurred (1) or not (0). The model estimates failure risk for each block, allowing maintenance teams to rank blocks by risk and prioritise inspections.

### Data splitting

The dataset was divided using a stratified 80/20 train-test split to preserve the proportion of failures in both sets.

| Dataset       | Blocks | Failures | No failure | Purpose                                                         |
| ------------- | ------ | -------- | ---------- | --------------------------------------------------------------- |
| Training      | 364    | 134      | 230        | Feature selection, hyperparameter tuning and threshold analysis |
| Held-out test | 92     | 34       | 58         | Final model evaluation on unseen data                           |

### Experimental procedure

1. **Data understanding and preparation:** Examine variable types, missing values, distributions and recording errors.
2. **Data splitting:** Apply a stratified 80/20 split and reserve the test set for final evaluation.
3. **Feature selection:** Assess the contribution of numerical and categorical predictors using statistical analysis and cross-validation.
4. **Model training and tuning:** Compare logistic regression, decision tree and neural network configurations using repeated stratified 10-fold cross-validation (3 repeats, 30 validation scores per configuration).
5. **Model selection:** Select the final model based on validation performance, generalisation and interpretability.
6. **Final evaluation:** Refit the selected model on all 364 training blocks and evaluate it on the 92 held-out blocks.
7. **Further analysis:** Examine feature contributions, individual prediction errors, seasonal performance and alternative warning thresholds.

All model configurations used the same cross-validation folds with random seed 42. Imputation, encoding and standardisation were fitted within each training fold to prevent preprocessing leakage.

### Evaluation metric

Mean validation ROC-AUC was used as the primary model selection metric. ROC-AUC measures the probability that a randomly selected failed block receives a higher risk score than a randomly selected non-failed block, with half credit for tied scores [1].

This is particularly relevant when inspection resources are limited, as maintenance teams need to prioritise the highest-risk blocks. Accuracy alone can be misleading: predicting no failure for every block would achieve 63.2% accuracy while missing all 168 failures.

Precision, recall, F1-score and the confusion matrix were also used to assess classification performance and the practical consequences of prediction errors.

[Methodology diagram](figs/Fig1_methodology_flow.png)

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

A flexibility threshold of 60 was chosen because it lies within the clear gap between the 454 remaining observations (24.92–40.45) and the two anomalous readings (both 91.16). Any threshold within this gap would identify the same two observations. Their inconsistency with the strong relationship between material flexibility and surface debris (r = 0.972) further supported treating them as probable recording errors rather than genuine extreme measurements.

Flexibility values above 60 were therefore treated as missing, increasing the number of missing numeric entries from 11 to 13. Median imputation retained all 456 blocks, with imputation statistics fitted separately within each training fold. The flexibility median for the final training set was 31.94. Two spelling corrections merged `sumer` with `summer` and `morni7ng` with `morning`, preventing the creation of categories containing only one observation.

The model encoded each season as a separate indicator. Assigning seasons the numbers 1 to 4 would impose an ordering and equal steps between seasons. Logistic regression and the neural network also standardised the numeric inputs, so a change of one training standard deviation had the same scale for age, density and debris. The decision tree kept the original units because its splits depend on the order of the measurements. Encoding, imputation and scaling were fitted inside each training fold.

### Feature Selection and Justification

The contribution of each predictor group was evaluated by progressively adding categorical variables to the eight numerical measurements. Hyperparameters were kept fixed within each model family to assess changes in mean validation ROC-AUC.

| **Input features** | **Logistic regression** | **Decision tree** | **Neural network** |
|---|---:|---:|---:|
| Eight numerical measurements | 0.9280 | 0.8932 | 0.9254 |
| + Inspection season | **0.9644** | **0.9463** | **0.9631** |
| + Inspection window | 0.9642 | 0.9463 | 0.9619 |
| + Inspector ID | 0.9632 | 0.9422 | 0.9623 |

**Inspection season:** Adding season improved validation ROC-AUC across all three models, with gains of 0.0364 for logistic regression, 0.0531 for the decision tree and 0.0377 for the neural network. This was consistent with the training data, where 85.3% of summer blocks experienced failures (87/102), compared with only 3.0% of winter blocks (3/100). A chi-square test confirmed a statistically significant association between season and failure (χ² = 163.6, df = 3, *p* < 0.001).

**Inspection window and inspector ID:** Neither variable showed a statistically significant association with failure (*p* = 0.359 and *p* = 0.444, respectively). Adding them after season provided no consistent improvement in validation performance.

**Final feature selection:** The eight numerical measurements and inspection season were retained for all three model families. Inspection window and inspector ID were excluded because they provided no consistent additional predictive value under the evaluated configurations.

[Full feature comparison results](https://github.com/minh070607/Machine_learning_assignment/blob/main/out/ablation.csv)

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

Five networks used one hidden layer with 3, 5, 10, 20 or 50 units. A sixth used two layers with 10 units each. All used ReLU activation and the L-BFGS solver. The second parameter, `alpha`, controlled the L2 penalty on the weights. The search increased the penalty tenfold at each step so that each architecture could be compared under both weak and strong regularisation [5].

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

L1 logistic regression led the neural network by 0.0013 in mean AUC. With such a narrow margin, recall and the size of the training-validation gap also mattered. Among the three family winners, L1 caught the largest share of failures in validation (0.859) and had the smallest gap (0.0072). Its six non-zero coefficients also made it possible to trace an individual warning back to the measurements [3]. The selected model was refitted on all 364 training blocks. SD is the standard deviation over the 30 folds. The poster rounds SD to three decimal places directly from the full-precision scores.

## Held-out results and errors

The warning threshold was 0.50. Rows are actual outcomes and columns are the model's decisions.

| Actual outcome | No warning | Warning |
|---|---:|---:|
| No failure | 57 | 1 |
| Failure | 3 | 31 |

At that threshold, 88 of 92 decisions were correct (95.7% accuracy). Of the 32 blocks flagged, 31 failed (96.9% precision). Of the 34 actual failures, the model caught 31 (91.2% recall). F1, which combines precision and recall, was 0.939. If every warning had prompted an inspection, one visit would have gone to a block that did not fail. Three failures would have received no warning.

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

The block on line 305 of `urbandata.csv` failed during a summer inspection. Starting with summer and average numeric inputs, the model assigned 78% risk. Substituting the block's older infrastructure raised the estimate to 82%. Its lower surface debris brought the estimate to 79%, and its low asset density brought it down to **46%**, below the 50% warning threshold. The notebook reconstructs these four estimates from the fitted model, substituting one recorded measurement at a time. Line 305 counts the CSV header as line 1. [Source data](urbandata.csv)

Two of the three missed test failures occurred in summer and one in autumn. All three had asset density below the training mean. Three cases are too few to justify changing the coefficient, but they identify a specific group to examine when more failures are recorded.

### Seasonal risk and detection gaps

The failure rate below uses all 456 blocks. Detection and false alarms use one out-of-fold prediction per **training** block at threshold 0.50. In this additional ten-fold pass, each block was scored by a model fitted on the other nine folds.

| Season | Failures / all blocks | Failure rate | Training failures caught | Training false alarms / blocks without failure |
|---|---:|---:|---:|---:|
| Winter | 3 / 115 | 2.6% | 2 / 3 | 0 / 97 |
| Spring | 11 / 85 | 12.9% | 6 / 11 | 6 / 54 |
| Autumn | 39 / 122 | 32.0% | 25 / 33 | 3 / 64 |
| Summer | 115 / 134 | 85.8% | 83 / 87 | 3 / 15 |

Summer accounted for 29% of blocks and 68% of failures. There were only 14 failures across winter and spring in the training set. The model caught 95% of summer training failures, compared with 55% in spring. Winter recall was based on just three failures, so one different prediction would change it by 33 percentage points. The held-out set contained no winter or spring failures. Its high overall recall therefore gives no direct estimate of detection in those seasons. [Seasonal error analysis](figs/Fig7_errors_by_season.png)

## Choosing a maintenance threshold

Lowering the threshold sends more blocks for inspection. The operational question is how many extra inspections are warranted to catch an additional failure. The poster assigns five units of cost to each missed failure and one to each false alarm. This lets the team compare the consequences of changing the threshold [6]. The table applies that assumption to the same 364 out-of-fold training predictions at each threshold. Cost is measured in false-alarm units.

| Warning threshold | Failures missed | False alarms | Inspections flagged | Estimated cost (5 x misses + false alarms) |
|---|---:|---:|---:|---:|
| 0.50 | 18 | 12 | 128 | 102 |
| 0.30 | 10 | 26 | 150 | 76 |
| 0.16 | 5 | 41 | 170 | 66 |

Moving from 0.50 to 0.16 caught 13 additional failures and added 29 false alarms. Together these account for 42 extra inspections. The estimated cost fell from 102 (5 x 18 + 12) to 66 (5 x 5 + 41), a reduction of **35%**. A team able to make only 150 visits among these 364 blocks could accommodate the 0.30 threshold. The 0.16 threshold would require another 20 visits. Actual staffing and the cost of service disruption determine which trade-off is practical. The 35% saving applies to the training predictions under the assumed costs. The held-out test used 0.50. The underlying counts, inspection totals and costs are in the `threshold_oof` section of the [saved results](out/numbers.json).

## Limitations and conclusion

The flexibility rule was informed by the full dataset, and predictor screening used all 364 training blocks before cross-validation. Selecting the highest mean from 76 configurations can also favour a configuration that happened to suit these folds [2]. The test set was kept out of model selection, but it contained only 34 failures. A random split of these blocks leaves performance in a different district or a later monitoring period untested.

For this sample, L1 logistic regression provides a practical inspection ranking. It detected 31 held-out failures with one false alarm, and its coefficients explain why an individual block moved up or down the list. The next test is whether that ranking holds in another district and monitoring period. In particular, more spring and winter failures are needed to estimate seasonal recall. The three misses on low-density blocks also give a reason to investigate risk factors beyond the measurements available here.

## Reproducing the results

Run the Python analysis from the repository root with the versions in `requirements.txt`.

~~~sh
python -m pip install -r requirements.txt
python analysis.py
~~~

The script reads `urbandata.csv` beside `analysis.py` and writes results to `out/` in the working directory. It reuses the saved grid and feature comparison tables when present. To repeat every fit, start in an empty working directory and run the script using its full path. The notebook refits the grid by default and compares its results with `out/numbers.json` in the last cell. To regenerate the figures, install Graphviz and run `python figures.py` from the repository root. [Analysis script](analysis.py) - [Results and coefficients](out/numbers.json) - [Notebook](analysis_notebook.ipynb)

The tuning tables above report the saved poster run (Python 3.13.18, pandas 3.0.5, scikit-learn 1.9.1). In a full Windows refit with the repository dependencies, all 12 logistic regression and 28 tree AUCs matched. Of the 36 neural network settings, 21 matched to three decimal places. The largest difference was 0.0039 AUC. The best network still had two layers of 10 units and alpha = 10 (0.9630 on refit, 0.9631 on the poster). Checking that network again on Windows with pandas 3.0.5 and scikit-learn 1.9.1 also gave 0.9630. The notebook also reported a fold SD of 0.0401 for this network (poster run 0.0402) and an AUC of 0.9253 using only numeric features (poster run 0.9254). The three highest-ranked settings stayed the same. The L1 model reproduced every saved test and out-of-fold risk score, including the missed-failure example and the threshold counts.

Open the Orange workflow with `urbandata.csv` in the same folder. It compares the three highest-scoring configurations across the full Python grid - L1 logistic regression with C = 1 (0.9644), L2 logistic regression with C = 1 (0.9640), and the two-layer neural network with alpha = 10 (0.9631). Orange runs one ten-fold comparison and evaluates the L1 model on held-out data. The poster's model-comparison table uses the repeated Python cross-validation scores. Its confusion matrix and 0.997 AUC come from the separate Python test split. [Orange workflow](Urban_failure_Orange_workflow.ows)

## References

1. Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters*, 27, 861-874. [Article](https://doi.org/10.1016/j.patrec.2005.10.010)
2. Cawley, G. C. and Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079-2107. [Article](https://www.jmlr.org/papers/volume11/cawley10a/cawley10a.pdf)
3. Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. [Article](https://doi.org/10.1038/s42256-019-0048-x)
4. Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B*, 58, 267-288. [Article](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
5. Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning*, 2nd ed. Springer. [Book](https://doi.org/10.1007/978-0-387-84858-7)
6. Elkan, C. (2001). The foundations of cost-sensitive learning. *IJCAI*. [Paper](https://cseweb.ucsd.edu/~elkan/rescale.pdf)

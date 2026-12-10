# Predicting Urban Infrastructure Failure

**CSCU9M5 · Introduction to Machine Learning · Student 30065296**

The objective is to identify city blocks at risk of infrastructure failure so that maintenance teams can prioritise inspections. Of the 456 blocks studied, 168 experienced a failure. Logistic regression, a decision tree and a neural network were compared on their ability to rank these blocks by risk. **L1 logistic regression achieved the highest mean validation ROC-AUC (0.9644). At a warning threshold of 0.50, it detected 31 of 34 failures on the held-out test set and raised one false alarm.**

[View the A3 poster](poster.pdf) · [Read the analysis notebook](analysis_notebook.ipynb) · [Inspect all 76 tuning results](out/grid_results.csv)

## Project methodology

Each row represents one city block. The target is binary, with `failure = 1` for a recorded failure and `failure = 0` otherwise. Two decisions follow from this task. The first is which model ranks blocks most reliably. The second is how far down that ranking a maintenance team should inspect. The distinction matters because lowering a warning threshold can uncover additional failures even though the ranking stays the same.

| Sample | Blocks | Failures | No failure | Purpose |
|---|---:|---:|---:|---|
| Development | 364 | 134 | 230 | Screen variables, tune models and examine warning thresholds |
| Held-out test | 92 | 34 | 58 | Assess the selected model on unseen blocks |

A stratified 80/20 split preserved the proportion of failures in each sample. Within the development set, each configuration was fitted on nine folds and evaluated on the remaining fold. All ten folds took a turn as the validation fold. Repeating this process three times gave 30 validation scores per configuration. All configurations used the same splits, with random seed 42. The selected model was then refitted on all 364 development blocks.

## Data understanding and preparation

| Group | Variables | Use in the analysis |
|---|---|---|
| Structural | Material flexibility, structural mass ratio, infrastructure age, asset density | Four numerical predictors |
| Environmental | Recent precipitation, moisture stress, inspection season | Two numerical predictors and one categorical predictor |
| Operational | Surface debris, vibration exposure | Two numerical predictors |
| Inspection | Inspection window, inspector ID | Assessed for additional predictive value |

**Material flexibility.** Two readings of 91.16 stood apart from the remaining range of 24.92–40.45. Among the remaining observations, material flexibility correlated strongly with surface debris (*r* = 0.972). The debris readings for the two unusual blocks suggested flexibility values of approximately 31.3 and 32.1. This supported treating the recorded values as probable entry errors. The cleaning rule flagged flexibility values above 60 as missing. The regression estimates served as a cross-check. [Material flexibility histogram](figs/Fig2_histogram_material_flexibility.png)

**Missing values and recording errors.** The two flagged readings brought the total from 11 to 13 missing numerical values. Median imputation retained all 456 blocks and limited the influence of extreme readings on the replacement value. The spelling corrections `sumer → summer` and `morni7ng → morning` prevented single observations from forming separate categories.

**Fold-level preprocessing.** Each training fold supplied the medians used to fill missing values in its validation fold. Season was one-hot encoded so that each season had its own indicator. Logistic regression and the neural network also used standardised numerical variables. This puts weight penalties on comparable scales across predictors. The tree retained the original units because rescaling a numerical variable preserves the ordering used to split it. The final test transformation used medians, scales and categories fitted on the development set.

### Which inspection variables improved prediction?

The poster adds variables cumulatively. Each row below uses the best configuration selected for each model family and reports mean validation AUC.

| Predictors | Logistic regression | Decision tree | Neural network |
|---|---:|---:|---:|
| Eight numerical variables | 0.9280 | 0.8932 | 0.9254 |
| Add inspection season | **0.9644** | **0.9463** | **0.9631** |
| Add inspection window | 0.9642 | 0.9463 | 0.9619 |
| Add inspector ID as well | 0.9632 | 0.9422 | 0.9623 |

Season improved all three models. On the development set, the observed failure rate ranged from 3.0% in winter to 85.3% in summer (χ² = 163.6, 3 degrees of freedom, *p* < 0.001). Once season was included, inspection window and inspector ID added little. The selected input set therefore comprised the eight numerical variables and inspection season. [Feature-set comparison](out/ablation.csv)

## Modelling and hyperparameter selection

The primary metric was ROC-AUC. It measures how often a randomly chosen failed block receives a higher risk score than a randomly chosen block without failure, with half credit for a tie. This suits the maintenance objective because inspection capacity may change the warning threshold. Recall measures how many actual failures were detected. Precision measures how many warnings corresponded to actual failures. F1 summarises the balance between the two.

The tuning grids covered **12 logistic regression, 28 decision tree and 36 neural network configurations**. Each cell on the poster gives mean validation AUC across 30 folds, for a total of 2,280 fits in the grid comparison. Selection used the unrounded means. This explains why two cells can display the same three-decimal AUC while only one is highlighted. [Full tuning grid and fold statistics](out/grid_results.csv)

### A. Logistic regression — penalty and strength

Logistic regression adds the weighted predictors to estimate the log-odds of failure, then converts the result to a probability. Correlated measurements can carry much the same signal. **L1** penalises the sum of the absolute coefficients and can reduce individual coefficients to zero. **L2** penalises their squared values and can share weight across correlated predictors.

The poster expresses penalty strength as λ. The implementation uses its inverse, `C = 1/λ`. Moving right across the table therefore strengthens the penalty. The six settings span five orders of magnitude so that both excessive shrinkage and very weak regularisation can be observed.

| Penalty strength λ | 0.01 | 0.1 | 1 | 10 | 100 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Corresponding C | 100 | 10 | 1 | 0.1 | 0.01 | 0.001 |
| L1 validation AUC | 0.9603 | 0.9611 | **0.9644** | 0.9564 | 0.9211 | 0.5000 |
| L2 validation AUC | 0.9604 | 0.9611 | 0.9640 | 0.9581 | 0.9409 | 0.9332 |

**Selected setting: L1, λ = 1 (C = 1).** This setting retained enough signal to rank failures while removing redundant coefficients. With L1 at λ = 1,000, every feature weight fell to zero. All blocks then received the same score and AUC fell to 0.500. At the other end of the grid, weakening the L1 penalty from λ = 1 to 0.01 also reduced validation AUC, although the loss was much smaller. The solver was fixed at `liblinear`, with a maximum of 10,000 iterations. Solver and iteration limit were held constant across the 12 fits per fold.

### B. Decision tree — maximum depth and minimum leaf size

The tree partitions blocks by a sequence of rules. At each split, Gini impurity measures how mixed the two outcome classes are in the resulting groups. Two hyperparameters control how specific the rules can become.

| Hyperparameter | Values tested | Effect |
|---|---|---|
| Maximum depth | 2, 3, 4, 5, 6, 8, unlimited | Limits the number of successive splits along a path |
| Minimum samples per leaf | 1, 5, 10, 20 | Sets the minimum number of training blocks supporting a terminal group |

**Selected setting: maximum depth 5, minimum leaf size 10.** Holding leaf size at 10 and increasing depth from 2 to 5 raised validation AUC from approximately 0.911 to 0.9463. At depth 5, allowing single-block leaves reduced AUC to 0.861, while requiring 20 blocks per leaf gave 0.940. The clearest evidence of overfitting came from the unlimited-depth tree with single-block leaves. It achieved training AUC 1.000 but validation AUC only 0.8644. The 10-block minimum gave each terminal risk estimate a broader base of observations.

### C. Neural network — architecture and weight penalty

The multilayer perceptron (MLP) used ReLU hidden units to represent non-linear relationships. A single layer with 3, 5, 10, 20 or 50 units tested the effect of increasing width. A sixth architecture, **(10, 10)**, used two successive hidden layers of ten units each. Every architecture was evaluated with six L2 penalty strengths, **α = 0.0001, 0.001, 0.01, 0.1, 1 and 10**. Larger α discourages large weights. ReLU, the L-BFGS solver, seed 42 and a limit of 5,000 iterations were fixed, leaving architecture and penalty strength as the two tuning decisions.

**Selected setting: (10, 10), α = 10.** With this architecture and α = 0.0001, mean training AUC was almost 1.000 while validation AUC was 0.9292. Increasing α to 10 brought training AUC down to 0.9711 and raised validation AUC to 0.9631. At α = 10 the single-layer networks all scored about 0.961. In this dataset, controlling the magnitude of the weights did more for the two-layer network than the small difference between the best two-layer and single-layer scores. The selected α was the strongest penalty tested. [Architecture and penalty comparisons](figs/Fig3_hyperparameter_grid_AUC.png)

### Compare and select

| Best configuration | Mean CV AUC ± fold SD | Mean CV F1 | Mean CV recall | Training AUC − validation AUC |
|---|---:|---:|---:|---:|
| Logistic regression · L1, λ = 1 | **0.9644 ± 0.0382** | **0.882** | **0.859** | **0.0072** |
| Decision tree · depth 5, leaf 10 | 0.9463 ± 0.0515 | 0.833 | 0.814 | 0.0336 |
| Neural network · (10, 10), α = 10 | 0.9631 ± 0.0402 | 0.867 | 0.841 | 0.0080 |

Logistic regression led the neural network by only 0.0013 mean AUC. That narrow lead, by itself, offers little evidence of a material difference. The choice also reflects higher recall, a small training-to-validation gap and coefficients that explain how individual measurements contribute to risk. Fold SD describes variation across the validation folds. It does not give a confidence interval for the difference between models.

## Results and errors

At the 0.50 threshold, the selected model flagged 32 of the 92 held-out blocks for inspection.

| Actual outcome | Predicted no failure | Predicted failure |
|---|---:|---:|
| No failure | 57 | 1 |
| Failure | 3 | 31 |

Of the 32 warnings, 31 corresponded to a failure (**precision 96.9%**). Of the 34 recorded failures, 31 were detected (**recall 91.2%**). Overall, 88 of 92 decisions were correct (**accuracy 95.7%**, **F1 0.939**). The ROC-AUC of **0.997** measures ranking across thresholds. Its 95% interval of **0.989–1.000** was estimated from 2,000 stratified bootstrap resamples of the held-out predictions. The three missed failures remain important for maintenance even with this high AUC. [Held-out ROC curve](figs/Fig5_ROC_curve.png)

### Condition matters more than age in the fitted model

Holding the other predictors fixed, a one-standard-deviation increase in surface debris multiplied the estimated odds of failure by **4.20**. The corresponding multipliers were **3.02** for asset density and **1.18** for infrastructure age. These relate to odds, defined as *p*/(1 − *p*). For example, starting from a risk of 20%, multiplying the odds by 4.20 would raise estimated risk to about 51%. Standardisation makes these comparisons meaningful even though the three measurements use different scales.

L1 reduced the other five numerical coefficients to zero. Material flexibility illustrates why a measurement can be informative on its own yet contribute little once surface debris is included. The fitted associations identify blocks for closer inspection. Establishing whether changing any one condition prevents failure would require further evidence. [Final-model odds ratios](figs/Fig6_odds_ratios_final_model.png)

### Seasonal risk and detection gaps

| Inspection season | Observed failure rate, all 456 blocks | Failures caught, development predictions at 0.50 |
|---|---:|---:|
| Winter | 3% | 2 of 3 |
| Spring | 13% | 6 of 11 |
| Autumn | 32% | 25 of 33 |
| Summer | 86% | 83 of 87 |

Summer accounted for 29% of blocks and 68% of failures. The last column uses one out-of-fold prediction per development block, so each block was scored by a model fitted on the other folds. Winter and spring together contributed only 14 development failures. The held-out set contained no failures in either season, leaving test recall for those seasons undefined. More observations in the quieter seasons would help establish whether the detection gap persists. [Seasonal error analysis](figs/Fig7_errors_by_season.png)

The poster traces one missed summer failure. The estimated risk was 78% at the summer step, rose to 82% with older infrastructure, fell to 79% with lower debris and reached 46% once low asset density was included. That final contribution took the block below the 50% warning threshold. The sequence explains the calculation for one block. All three missed test failures had below-average asset density, a pattern worth investigating in a larger sample.

### Choosing a maintenance threshold

Lowering the threshold allows a team to catch more failures at the cost of extra inspections. The following comparison uses the same 364 out-of-fold development predictions at each threshold. A missed failure is assumed to cost five times as much as a false alarm.

| Warning threshold | Missed failures | False alarms | Blocks flagged | Estimated cost, 5 × misses + false alarms |
|---|---:|---:|---:|---:|
| 0.50 | 18 | 12 | 128 | 102 |
| 0.30 | 10 | 26 | 150 | 76 |
| 0.16 | 5 | 41 | 170 | 66 |

Moving from 0.50 to 0.16 caught 13 additional failures and added 29 false alarms. Under the assumed costs, that saves 65 units in missed failures at the expense of 29 units in false alarms, a net saving of 36 units out of 102 (**35% lower estimated cost**). The team would need capacity for 42 additional inspections. The appropriate threshold depends on the actual cost of disruption and the number of warnings the team can investigate. The held-out performance reported above uses 0.50 throughout.

## Conclusion

Surface debris, asset density and inspection season carried much of the information used to rank failure risk. A relatively simple model retained these signals and detected 31 of 34 held-out failures. For preventive maintenance, its main value is a ranked inspection list with an explicit trade-off between missed failures and inspection workload. Validation on other locations and on more winter and spring failures would help establish how well that list transfers to new conditions.

## Reproducing the analysis

The [Python analysis](analysis.py) reads the [456-block dataset](urbandata.csv). From the repository root, run the following commands in a Python environment compatible with the [pinned dependencies](requirements.txt).

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script reuses the saved tuning and feature-comparison tables when they already exist in `out/`. To recompute all grid and feature-set evaluations, run the script from a fresh working directory with no existing `out/` folder, passing the path to `analysis.py`. The script locates the input CSV alongside itself and writes results under the current working directory.

The [results file](out/numbers.json) contains the split counts, selected configurations, test metrics, coefficients and seasonal error counts. The [out-of-fold scores](out/oof.npy) and [development labels](out/y_train.npy) supply the threshold comparison. The [Orange workflow](Urban_failure_Orange_workflow.ows) accompanies the Python analysis.

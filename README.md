# Predicting urban infrastructure failure

CSCU9M5 - Introduction to Machine Learning - Student 30065296

Of the 456 city blocks in the dataset, 168 had a recorded infrastructure failure. L1 logistic regression flagged 31 of the 34 failures in the test set and raised one false alarm.

[Poster](poster.pdf) - [Analysis notebook](analysis_notebook.ipynb) - [Orange workflow](Urban_failure_Orange_workflow.ows)

## Data and methods

The stratified split reserved 364 blocks for training and 92 for testing. Two material flexibility readings of 91.16 were set to missing. Each training fold supplied its own medians. The final model used eight numeric measurements and inspection season.

The Python analysis compared 76 logistic regression, decision tree and neural network settings using 10-fold stratified cross-validation repeated three times. The three highest mean validation ROC-AUC scores were:

| Model | Settings | Mean ROC-AUC |
|---|---|---:|
| Logistic regression | L1, C = 1 | 0.9644 |
| Logistic regression | L2, C = 1 | 0.9640 |
| Neural network | Hidden layers (10, 10), alpha = 10 | 0.9631 |

The Orange workflow compares these three settings in one 10-fold run and evaluates the L1 model on held-out data. Open the workflow with `urbandata.csv` in the same folder. The table above comes from the [full Python grid](out/grid_results.csv).

## Test results

At a threshold of 0.50, the L1 model missed three failures. Test ROC-AUC was 0.997, recall was 91.2% and precision was 96.9%. The test set contained no winter or spring failures, so recall in those seasons remains uncertain.

## Run the analysis

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script reuses the tuning and feature comparison tables in `out/`. To rebuild them, run the script by its full path from an empty working directory. To regenerate the figures, install Graphviz and run `python figures.py` from the repository root.

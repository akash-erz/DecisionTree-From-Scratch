# Decision Tree Classification from Scratch

A machine learning project implementing a **Decision Tree classifier
from scratch** and evaluating it on the **UCI Adult (Census Income)
Dataset**.

The project focuses on understanding how different split criteria
behave, how numerical and categorical features are handled, and how tree
complexity affects overfitting and generalization.

## Project Overview

The objective is to build a custom decision tree without relying on a
machine-learning library for the core tree-building logic.

The implementation supports:

-   Categorical features using **multiway splits**
-   Numerical features using **binary threshold splits**
-   Missing-value handling
-   Deterministic feature/split selection
-   Multiple impurity and split criteria:
    -   Gini Index
    -   Entropy / Information Gain
    -   Gain Ratio
    -   Misclassification Error
-   Tree depth and complexity analysis
-   Label-noise experiments
-   Final evaluation using accuracy, precision, recall, F1-score, and a
    confusion matrix

## Dataset

The project uses the **UCI Adult (Census Income) Dataset**.

The task is binary classification:

-   `0` → income `<= 50K`
-   `1` → income `> 50K`

The dataset contains both categorical and numerical attributes,
including:

-   `age`
-   `workclass`
-   `education`
-   `education-num`
-   `marital-status`
-   `occupation`
-   `relationship`
-   `race`
-   `sex`
-   `capital-gain`
-   `capital-loss`
-   `hours-per-week`
-   `native-country`

### Preprocessing

The notebook:

1.  Downloads `adult.data` if it is not already present.
2.  Removes whitespace and the period from the income labels.
3.  Converts the income target into a binary `label`.
4.  Replaces missing values represented by `?` with `Unknown`.
5.  Performs an 80/20 stratified train-validation split.
6.  Uses random seed `42` for reproducibility.
7.  Keeps `adult.test` separate for final evaluation.

The training set contains **26,048 instances**, while the validation set
contains **6,513 instances**.

## Implementation

### 1. Gini Index

The Gini Index measures node impurity using the class probabilities.

``` text
Gini(D) = 1 - Σ pᵢ²
```

### 2. Entropy and Information Gain

Entropy measures the uncertainty in a node.

``` text
Entropy(D) = -Σ pᵢ log₂(pᵢ)
```

Information Gain is the reduction in entropy after a split.

### 3. Gain Ratio

Gain Ratio normalizes Information Gain using Split Information. This
helps reduce the preference for attributes that create highly fragmented
partitions.

``` text
Gain Ratio = Information Gain / Split Information
```

### 4. Misclassification Error

The implementation also evaluates the fraction of samples that do not
belong to the majority class.

``` text
Error(D) = 1 - max(pᵢ)
```

## Split Handling

### Numerical Features

For numerical attributes, candidate thresholds are generated from the
midpoints between consecutive sorted unique values.

Each threshold creates a binary split:

``` text
X <= threshold
X > threshold
```

For example, the `age` experiment evaluated **70 candidate thresholds**.

The best Gini threshold for `age` was:

``` text
29.50
```

with a Gini gain of approximately:

``` text
0.029968
```

### Categorical Features

Categorical attributes use multiway splitting, where each distinct
category becomes a separate child node.

For example, `relationship` was selected as the root feature by both
Gini and Entropy in the root-split experiment.

## Experimental Analysis

### Root Split Comparison

At `max_depth = 1`, the criteria selected different root splits:

  ---------------------------------------------------------------------------
  Criterion           Root Feature     Split Type                  Gain Score
  ------------------- ---------------- ---------------- ---------------------
  Gini                `relationship`   Categorical                   0.074918
                                       Multiway         

  Entropy             `relationship`   Categorical                   0.164878
                                       Multiway         

  Gain Ratio          `capital-gain`   Continuous                    0.337713
                                       Binary           

  Misclassification   `capital-gain`   Continuous                    0.042844
  Error                                Binary           
  ---------------------------------------------------------------------------

This demonstrates that different impurity measures can rank the same
candidate splits differently.

### Multiway vs Binary Categorical Splits

For the `race` feature:

-   Multiway Gini Gain: **0.003907**
-   Best Binary Gini Gain: **0.003888**
-   Best binary partition: `White` + `Asian-Pac-Islander` versus the
    remaining categories

### Information Gain Trap

An artificial `UniqueID` feature was introduced to demonstrate the bias
of Information Gain toward highly fragmented features.

With the artificial identifier:

  Criterion    Root Split         Train Accuracy   Validation Accuracy
  ------------ ---------------- ---------------- ---------------------
  Entropy      `UniqueID`                100.00%                75.93%
  Gain Ratio   `capital-gain`             80.04%                80.29%

The experiment shows how a feature can appear extremely useful for
training while providing poor generalization.

### Redundant Features

The dataset contains overlapping information between:

-   `education`
-   `education-num`

For example, `Bachelors` corresponds to `13`, `Masters` to `14`, and
`Doctorate` to `16`.

Including both features therefore provides little additional predictive
information.

## Overfitting and Noise

Tree depth was varied to study the relationship between model complexity
and generalization.

A representative depth sweep produced:

    Max Depth   Nodes   Leaves   Train Accuracy   Validation Accuracy
  ----------- ------- -------- ---------------- ---------------------
            1       7        6           75.92%                75.93%
            3     272      230           84.66%                84.43%
            5   1,709    1,322           87.56%                84.39%
            8   4,573    3,057           92.49%                83.28%
           10   5,959    3,817           94.77%                82.48%
           12   7,015    4,365           96.46%                82.11%
           15   8,054    4,894           98.18%                81.56%

As depth increases, training accuracy rises while validation accuracy
eventually decreases. This provides clear evidence of overfitting.

A second experiment randomly flipped **10% of the training labels**.
Under label noise, an unlimited-depth tree grew to **14,057 nodes** and
validation accuracy dropped to **73.16%**, showing that highly complex
trees can memorize noisy training examples.

## Final Model

The final model uses:

``` text
Criterion  : Gini Index
Max Depth  : 5
Random Seed: 42
```

The depth was limited to 5 because the validation experiments indicated
that deeper trees began to overfit.

### Final Performance

On the unseen `adult.test` dataset:

-   **Accuracy:** 84.26%
-   **Precision:** 70.5%
-   **Recall:** 57.3%

The precision/recall difference is associated with the class imbalance
in the Adult dataset.

## Project Structure

A recommended GitHub repository layout is:

``` text
.
├── apr_project.ipynb
├── apr_project_Report.pdf
├── adult.data
├── adult.test
├── README.md
└── requirements.txt
```

> `adult.data` and `adult.test` may be downloaded automatically by the
> notebook or supplied separately, depending on how the repository is
> configured.

## Requirements

The notebook uses:

-   Python 3
-   NumPy
-   Pandas
-   Matplotlib
-   Scikit-learn
-   Jupyter Notebook / JupyterLab

Create a virtual environment if desired, then install the dependencies:

``` bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

Alternatively, create a `requirements.txt` containing:

``` text
numpy
pandas
matplotlib
scikit-learn
jupyter
```

## How to Run

### Option 1: Jupyter Notebook

Clone the repository and enter the project directory:

``` bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_NAME>
```

Install the dependencies:

``` bash
pip install -r requirements.txt
```

Start Jupyter:

``` bash
jupyter notebook
```

Open:

``` text
apr_project.ipynb
```

Run the notebook cells from top to bottom.

### Option 2: Google Colab

Upload `apr_project.ipynb` to Google Colab and execute the cells
sequentially.

The notebook contains code to download the Adult training dataset when
`adult.data` is not already available.

## Reproducibility

The project uses:

``` python
RANDOM_SEED = 42
```

The train-validation split is stratified, making the experiments
reproducible when run with the same software/data environment.

## Key Takeaways

1.  Different split criteria can select completely different root
    features.
2.  Gini and Entropy favored `relationship` in the root-split
    experiment, while Gain Ratio and Misclassification Error favored
    `capital-gain`.
3.  Numerical features can be split by systematically evaluating
    candidate thresholds.
4.  Multiway categorical splitting can outperform the best binary
    partition for a categorical feature in this implementation.
5.  Information Gain can favor high-cardinality features such as an
    artificial `UniqueID`.
6.  Gain Ratio can reduce the attractiveness of highly fragmented
    features.
7.  Increasing tree depth improves training accuracy but can reduce
    validation performance.
8.  Label noise makes overfitting substantially worse.
9.  A depth-limited Gini tree provided the selected final model with a
    test accuracy of **84.26%**.

## Team Members

-   **2611AI13** --- Core `CustomDecisionTree` implementation, recursive
    tree construction, categorical/numerical splitting, Gini, Entropy,
    and deterministic tie-breaking.
-   **2611AI07** --- Experimental analysis, Gain Ratio,
    Misclassification Error, threshold evaluation, categorical partition
    analysis, UniqueID experiment, redundant-feature analysis, depth and
    noise experiments.
-   **2611AI08** --- Data preprocessing, EDA, dataset preparation, final
    evaluation, confusion matrix, metrics, report organization, and
    documentation.

## Report

The detailed project report contains the mathematical formulation,
experimental results, analysis, figures, and final evaluation.

## License

This project was developed as an academic machine learning assignment.
If you publish it publicly, add the license required by your course or
institution.

# Pima Diabetes Risk Prediction

A Python machine-learning analysis that predicts whether a patient is likely to test positive for diabetes using the Pima Indians Diabetes dataset. The project compares baseline and rebalanced logistic regression models and includes data exploration, preprocessing, model evaluation, and visualization.

## Dataset

The analysis uses 768 patient records with eight predictor features and one binary outcome:

| Feature | Description |
|---|---|
| `Pregnancies` | Number of pregnancies |
| `Glucose` | Plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/mL) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Measure of diabetes hereditary risk |
| `Age` | Age in years |
| `Outcome` | `1` for positive, `0` for negative |

`Pima_Diabetes_DATA.csv` is included as a local 768-row copy. The local file places `Outcome` (also named `Diabetes`) in the first column. `project_3.py` and `project_3.ipynb` download the canonical CSV at runtime and assign the standard nine column names.

## Analysis Workflow

The implementation in `project_3.py` and the notebook performs the following steps:

1. Load and summarize the dataset.
2. Plot pairwise relationships for glucose, BMI, age, and pregnancies.
3. Split the data into 77.5% training and 22.5% test sets using stratification and `random_state=10`.
4. Replace medically implausible zero values with `NaN`.
5. Impute missing values using medians calculated from the training set only.
6. Oversample 109 positive training records to bring the training outcome ratio closer to 45% positive.
7. Standardize all predictor features.
8. Train and compare:
   - A baseline logistic regression model trained on the original training classes.
   - A proposed logistic regression model trained on the oversampled training set.
9. Evaluate both models and visualize the proposed model's ROC and precision-recall curves.

The random split and resampling are reproducible with `random_state=10`.

## Requirements

- Python 3
- NumPy
- pandas
- seaborn
- Matplotlib
- scikit-learn

Install the dependencies:

```bash
python3 -m pip install numpy pandas seaborn matplotlib scikit-learn
```

The scripts need internet access when they download the dataset. A Jupyter environment is also required to open the notebook.

## Usage

Run the complete analysis from the repository root:

```bash
python3 project_3.py
```

For a headless environment:

```bash
MPLBACKEND=Agg python3 project_3.py
```

You can also open `project_3.ipynb` with Jupyter and run its code cell.

The script prints dataset shapes, zero-value counts, training class distributions, and both model's predictions and classification reports. It displays:

- Pairwise plots
- A feature correlation heatmap
- Baseline and proposed ROC curves
- A proposed-model confusion matrix
- A proposed-model precision-recall curve

Use an interactive Matplotlib backend to view plots; `MPLBACKEND=Agg` disables their display.

## Example Results

With the fixed random seed and current scikit-learn implementation, the test set contains 173 records. A typical run produces the following proposed-model metrics:

```text
Balanced Accuracy Score: 0.79
Log Loss Score: 0.486
Positive Prediction Value (Precision): 0.68
Sensitivity (Recall): 0.77
Specificity: 0.81
```

The proposed model's classification report is approximately:

```text
              precision    recall  f1-score   support

           0       0.87      0.81      0.83       113
           1       0.68      0.77      0.72        60

    accuracy                           0.79       173
   macro avg       0.77      0.79      0.78       173
weighted avg       0.80      0.79      0.79       173
```

Exact numbers and plots can vary with dependency versions. Oversampling improves positive-class recall in the example, at the cost of reduced specificity relative to the baseline model.

## Repository Structure

```text
.
├── Pima_Diabetes_DATA.csv  # Local copy of the 768-record dataset
├── project_3.py            # Script for preprocessing and model evaluation
├── project_3.ipynb         # Notebook containing the same analysis
└── README.md
```

## Modeling Notes

- **Missing values:** Zeroes in `BloodPressure`, `Glucose`, `Insulin`, `SkinThickness`, `BMI`, and `Age` are considered medically implausible.
- **Test isolation:** Imputation medians and scaling parameters are learned only from the training data.
- **Class balancing:** Oversampling is applied only to the training set; the test set remains unchanged.
- **Baseline model:** Logistic regression trained on the original, imbalanced training classes.
- **Proposed model:** Logistic regression trained on the oversampled training set, with `max_iter=5000`.
- **Evaluation:** Reports include accuracy, balanced accuracy, precision, recall, specificity, F1, log loss, confusion-matrix values, ROC AUC, and precision-recall AUC.

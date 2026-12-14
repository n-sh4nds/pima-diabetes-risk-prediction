# Pima Diabetes Risk Prediction

A Python machine-learning project that predicts whether a female patient of Pima Indian heritage is likely to have diabetes using the Pima Indians Diabetes dataset.

The project uses logistic regression and includes data cleaning, missing-value imputation, class balancing, feature scaling, model evaluation, and visualization.

## Dataset

`Pima_Diabetes_DATA.csv` contains 768 records with 9 columns:

| Column | Description |
|---|---|
| `Pregnancies` | Number of times pregnant |
| `Glucose` | 2-hour plasma glucose concentration |
| `BloodPressure` | Diastolic blood pressure (mm Hg) |
| `SkinThickness` | Triceps skinfold thickness (mm) |
| `Insulin` | 2-hour serum insulin (mu U/mL) |
| `BMI` | Body mass index |
| `DiabetesPedigreeFunction` | Diabetes heredity function |
| `Age` | Age in years |
| `Outcome` | Diabetes diagnosis: `1` positive, `0` negative |

The local CSV stores `Outcome` as the first column. The Python script instead downloads the same dataset from the canonical source and assigns the columns in a model-friendly order.

## Project Workflow

The full workflow is implemented in `project_3.py`:

1. Download the Pima Indians Diabetes dataset.
2. Split the data into 77.5% training and 22.5% test sets.
3. Replace zero values in columns where zero is medically invalid with `NaN`.
4. Impute those values using medians calculated only from the training set.
5. Resample 187 positive outcomes so the training classes are balanced.
6. Standardize all predictor features.
7. Fit a logistic regression classifier.
8. Generate predictions and evaluate the model.

The split and resampling operations use `random_state=10`, making the analysis reproducible.

## Requirements

- Python 3
- NumPy
- pandas
- seaborn
- Matplotlib
- scikit-learn

Install the dependencies with:

```bash
python3 -m pip install numpy pandas seaborn matplotlib scikit-learn
```

An active internet connection is required because `project_3.py` downloads the dataset at runtime.

## Usage

Run the complete analysis from the repository root:

```bash
python3 project_3.py
```

The script prints:

- The original and split dataset shapes
- Training and test set sizes
- Training-class distributions before and after resampling
- Test-set predictions
- Confusion matrix
- Accuracy, balanced accuracy, precision, sensitivity, specificity, and F1 score

It also opens interactive confusion-matrix and ROC-curve plots.

For a headless environment, render with a noninteractive Matplotlib backend:

```bash
MPLBACKEND=Agg python3 project_3.py
```

## Example Output

With the fixed random seed and current scikit-learn implementation, the test set contains 173 records. A typical run produces:

```text
Confusion Matrix:
[[83 26]
 [17 47]]

Model Accuracy Score: 0.75
Balanced Accuracy Score: 0.75
Precision Score: 0.64
Sensitivity Recall Score: 0.73
Specificity Score: 0.76
F1 Score: 0.69
```

The ROC curve reports the model's area under the curve (AUC). Exact plot and score output can vary with dependency versions.

## Repository Structure

```text
.
├── Pima_Diabetes_DATA.csv  # Local copy of the 768-record dataset
├── project_3.py            # Data preparation, model training, and evaluation
└── README.md
```

## Model Notes

- **Imputation:** Zeroes in `BloodPressure`, `Glucose`, `Insulin`, `SkinThickness`, `BMI`, and `Age` are treated as missing and replaced with training-set medians.
- **Test isolation:** Imputation values and scaling statistics come only from training data.
- **Balancing:** Positive records are oversampled only in the training set; the test set is unchanged.
- **Model:** Logistic regression with `max_iter=1000`.
- **Metrics:** The project reports both standard and balanced accuracy because the outcome classes are not evenly represented.


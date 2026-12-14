"""
Purpose: To build and evaluate a model that can predict if female patients of Pima Indian heritage have tested positive for diabetes.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, roc_curve, roc_auc_score


def main():

    #### LOAD DATASET ####
    url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv'

    pima_column_names = [
        'Pregnancies', # number of times pregnant
        'Glucose', # plasma glucose concentration (2 hours in oral glucose tolerance test)
        'BloodPressure', # diastolic blood pressure (mm Hg)
        'SkinThickness', # triceps skin fold thickness (mm)
        'Insulin', # 2-hour serum insulin (mm U/mL)
        'BMI', # body mass index (weight in kg/(height in m)^2)
        'DiabetesPedigreeFunction', # family history of diabetes
        'Age', # age in years
        'Outcome' # class variable of 0 or 1 (1 = tested positive for diabetes)
    ]

    pima = pd.read_csv(url, names=pima_column_names) # convert data to Pandas DataFrame

    print("\nPima Diabetes Data Summary:")
    pima.info() # print info of original dataset
    print("\n")
    print(pima.head(10)) # print first 10 rows


    #### PRE-MODELING ####

    # select numeric features used for prediction
    predictors = pima[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]

    # select target feature
    target = pima['Outcome']

    # partition data set by randomly placing 22.5% of data in the test set and the remaining 77.5% in the training set using a random seed of 10
    predictors_train, predictors_test, target_train, target_test = train_test_split(
        predictors, target, test_size=0.225, random_state=10
    )

    # confirm the data set was partitioned correctly: training set rows + test set rows = total rows in original data set?
    print("\nOriginal Dataset (Records, Attributes):")
    print(pima.shape)

    print("\nTraining Datasets (Records, Attributes):")
    print("Predictor Variable:", predictors_train.shape)
    print("Target Variable", target_train.shape) # only 1 outcome value per record therefore no columns should show in output

    print("\nTest Datasets (Records, Attributes):")
    print("Predictor Variable:", predictors_test.shape)
    print("Target Variable", target_test.shape) # only 1 outcome value per record therefore no columns should show in output

    # group together features where a value of zero should be invalid
    invalid_zero_columns = ['BloodPressure', 'Glucose', 'Insulin', 'SkinThickness', 'BMI', 'Age']

    # replace invalid values of zero with a missing value indicator (NaN) in both the training set and test set
    predictors_train[invalid_zero_columns] = predictors_train[invalid_zero_columns].replace(0, np.nan)
    predictors_test[invalid_zero_columns] = predictors_test[invalid_zero_columns].replace(0, np.nan)

    # find the median values for the invalid zero columns in the training set
    median_values = predictors_train[invalid_zero_columns].median()

    # use median values from the training set to replace missing values in both sets so the test data does not determine the imputation values when checking the model
    predictors_train[invalid_zero_columns] = predictors_train[invalid_zero_columns].fillna(median_values)
    predictors_test[invalid_zero_columns] = predictors_test[invalid_zero_columns].fillna(median_values)

    # check value counts for the training set of the target variable before deciding to balance the classes
    print("\nTraining Set Value Counts for Target Variable:")
    print(target_train.value_counts())

    # I am choosing to balance the training data set by resampling a portion of the Class 1 records so that the proportions of Class 1 outcomes is increased and more similar to the proportion of Class 0 outcomes

    # make the minority and majority classes approximately equal in training
        # rare + x = p(records + x)
        # rare = the current number of class 1 outcomes
        # p = the desired proportion for class 1 outcomes = 50%
        # records = total number of rows in the training set
        # 204 + x = 0.50(595 + x)
        # x = 187
        # resample 187 Class 1 records

    to_resample = target_train.loc[target_train == 1]
    target_resample = to_resample.sample(n=187, replace=True, random_state=10) # randomly draw 187 Class 1 records from Outcome column in training set and replace them
    predictors_resample = predictors_train.loc[target_resample.index]

    target_rebal = pd.concat([target_train, target_resample]) # attach target_resample to target_train
    predictors_rebal = pd.concat([predictors_train, predictors_resample]) # attach predictors_resample to predictors_train

    # check that the training set now has the desired percentage of Class 1 outcome records
    print("\nTarget Variable Values After Resampling:")
    print(target_rebal.value_counts())

    # standardize the predictor features in both the training and test sets
    scaler = StandardScaler()
    scaler.fit(predictors_train)
    predictors_rebal = scaler.transform(predictors_rebal)
    predictors_test = scaler.transform(predictors_test)


    #### MODELING ####

    # use logistic regression model on the scaled training data
    pima_model = LogisticRegression(max_iter=1000)
    pima_model.fit(predictors_rebal, target_rebal)

    # use trained model to make predictions on unseen test data
    target_prediction = pima_model.predict(predictors_test)
    print("\nTarget Prediction:")
    print(target_prediction)


    #### MODEL EVALUATION ####

    # display confusion matrix
    cm = confusion_matrix(target_test, target_prediction)
    print("\nConfusion Matrix:")
    print(cm)

    plt.figure()
    sns.heatmap (
        cm,
        annot=True,
        fmt="d",
        cmap="coolwarm",
        xticklabels=["Predicted 0", "Predicted 1"],
        yticklabels=["Actual 0", "Actual 1"]
    )
    plt.xlabel("Predicted outcome")
    plt.ylabel("Actual outcome")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # calculate accuracy score
    model_accuracy = accuracy_score(target_test, target_prediction)
    print("\nModel Accuracy Score: ", round(model_accuracy, 2))

    # calculate balanced accuracy score
    bal_accuracy = balanced_accuracy_score(target_test, target_prediction, sample_weight=None, adjusted=False)
    print("\nBalanced Accuracy Score: ", round(bal_accuracy, 2))

    # calculate precision score
    precision = precision_score(target_test, target_prediction)
    print("\nPrecision Score: ", round(precision, 2))

    # calculate sensitivity score
    sensitivity = recall_score(target_test, target_prediction)
    print("\nSensitivity Recall Score: ", round(sensitivity, 2))

    # calculate specificity score
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn+fp)
    print("\nSpecificity Score: ", round(specificity, 2))

    # calculate F1 score
    f1 = f1_score(target_test, target_prediction)
    print("\nF1 Score: ", round(f1, 2))

    # display AUC score and ROC-AUC curve graph
    target_probability = pima_model.predict_proba(predictors_test)[:, 1]
    false_pos_rate, true_pos_rate, thresholds = roc_curve(target_test, target_probability)
    roc_auc = roc_auc_score(target_test, target_probability)

    plt.figure()
    plt.plot(false_pos_rate, true_pos_rate, label=f"ROC Curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.show()

main()

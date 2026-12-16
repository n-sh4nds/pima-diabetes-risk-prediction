"""
Purpose: To build and evaluate a model that can predict if patients have tested positive for diabetes.
Source: Pima Indians Diabetes Dataset from the National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, precision_recall_curve, classification_report, balanced_accuracy_score, roc_curve, auc, log_loss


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


    #### INITIAL DATA ANALYSIS ####
    print("\nPima Diabetes Data Summary:")
    pima.info() # print info of original dataset

    # summary of data
    print("\nSummary of Patient Records:")
    print(pima[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']].describe().round(1))

    # pairwise plots of highlighted features
    pima_pairplot = sns.pairplot(
        pima,
        vars=pima[['Glucose', 'BMI', 'Age', 'Pregnancies']],
        hue="Outcome",
        kind='reg',
        plot_kws={"scatter_kws": {"alpha": 0.2, "s": 15}},
        diag_kind='kde',
        height=1.3
    )
    plt.suptitle("Pairwise Plots")
    pima_pairplot.figure.tight_layout()
    plt.show()


    #### PARTITION DATA ####

    # select numeric features used for prediction data
    predictors = pima[['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']]

    # select target feature
    target = pima['Outcome']

    # split data set by randomly placing 22.5% in test set and 77.5% in the training set
    predictors_train, predictors_test, target_train, target_test = train_test_split(
        predictors, target, test_size=0.225, stratify=target, random_state=10
    )

    # confirm data was partitioned correctly
    print("\nOriginal Dataset (Records, Attributes): ", pima.shape)

    print("\nTraining Datasets (Records, Attributes)")
    print("Predictor Variables: ", predictors_train.shape)
    print("Target Variable: ", target_train.shape) # only 1 outcome value per record therefore no columns should show in output

    print("\nTest Datasets (Records, Attributes)")
    print("Predictor Variables: ", predictors_test.shape)
    print("Target Variable: ", target_test.shape) # only 1 outcome value per record therefore no columns should show in output


    #### PRE-PROCESSING ####

    # check how many of the predictor features in the dataset have zero values
    zero_analysis = pd.DataFrame({'Zero Value Count Before Preprocessing': (predictors == 0).sum()})
    print(f"\n{zero_analysis.round(2)}")

    # group together features where a value of zero is implausible
    invalid_zero_columns = ['BloodPressure', 'Glucose', 'Insulin', 'SkinThickness', 'BMI', 'Age']

    # replace invalid values of zero with a missing value indicator (NaN) in both the training set and test set
    predictors_train[invalid_zero_columns] = predictors_train[invalid_zero_columns].replace(0, np.nan)
    predictors_test[invalid_zero_columns] = predictors_test[invalid_zero_columns].replace(0, np.nan)

    # find the median values for the invalid zero columns in the training set
    median_values = predictors_train[invalid_zero_columns].median()

    # use median values from the training set to replace missing values in both sets so test data does not determine imputation values when checking the model
    predictors_train[invalid_zero_columns] = predictors_train[invalid_zero_columns].fillna(median_values)
    predictors_test[invalid_zero_columns] = predictors_test[invalid_zero_columns].fillna(median_values)

    # check value counts for training set of target variable before deciding to balance classes
    print("\nTraining Set Value Counts for Target Variable:")
    print(target_train.value_counts())

    #### PRE-MODELING ####

    # make minority and majority classes in training set more similar in proportion
        # rare + x = p(records + x)
        # rare = current number of class 1 outcomes
        # p = the desired proportion for class 1 outcomes = 45%
        # records = total number of rows in training set
        # 208 + x = 0.45(595 + x)
        # x = 108.64 = rounded to 109
        # resample 109 Class 1 records

    to_resample = target_train.loc[target_train == 1]
    target_resample = to_resample.sample(n=109, replace=True, random_state=10) # randomly draw class 1 records from Outcome column in training set and replace them
    predictors_resample = predictors_train.loc[target_resample.index]

    target_rebal = pd.concat([target_train, target_resample]) # attach target_resample to target_train
    predictors_rebal = pd.concat([predictors_train, predictors_resample]) # attach predictors_resample to predictors_train

    # check that the training set now has the desired percentage of Class 1 outcome records
    print("\nTarget Variable Value Counts After Resampling:")
    print(target_rebal.value_counts())

    # standardize the predictor features in training set and test set
    scaler = StandardScaler()
    scaler.fit(predictors_train)
    predictors_rebal = scaler.transform(predictors_rebal)
    predictors_test = scaler.transform(predictors_test)


    #### MODELING ####

    # train the baseline model without oversampling
    predictors_train_scaled = scaler.transform(predictors_train)

    baseline_model = LogisticRegression(max_iter=5000)
    baseline_model.fit(predictors_train_scaled, target_train)

    baseline_prediction = baseline_model.predict(predictors_test)
    print("\n\nBaseline Model Prediction:")
    print(baseline_prediction)

    # print classification report for baseline model
    print("\nBaseline Model Classification Report:")
    print(classification_report(target_test, baseline_prediction))

    # compute Receiver Operating Characteristic (ROC) Curve for baseline model
    baseline_probability = baseline_model.predict_proba(predictors_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(target_test, baseline_probability)
    base_roc_auc = auc(fpr, tpr) # calculate AUC (area under curve)

    plt.figure()
    plt.plot(fpr, tpr, color='gray', lw=2, label='ROC curve (area = %0.2f)' % base_roc_auc)
    plt.plot([0,1], [0,1], color='green', linestyle="--", )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Baseline Model ROC Curve")
    plt.legend(loc="lower right")
    plt.show() # display baseline ROC Curve graph

    # train proposed logistic regression model with scaled data
    pima_model = LogisticRegression(max_iter=5000)
    pima_model.fit(predictors_rebal, target_rebal)

    # use trained model to make predictions on unseen test data
    target_prediction = pima_model.predict(predictors_test)
    print("\n\nProposed Model Prediction:")
    print(target_prediction)


    #### MODEL EVALUATION ####

    # create correlation heatmap
    plt.figure()
    sns.heatmap(
        predictors_train.corr(),
        annot=True,
        cmap='spring',
        fmt='.2f',
        center=0
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.show()

    # compute confusion matrix (breakdown of true/false positives and true/false negatives)
    pima_cm = confusion_matrix(target_test, target_prediction)

    plt.figure()
    sns.heatmap ( # create confusion matrix heatmap with whole integer formatting and labels
        pima_cm,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=["negative (0)", "positive (1)"],
        yticklabels=["negative (0)", "positive (1)"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show() # display confusion matrix heatmap

    # compute proposed model ROC Curve (measures ability to distinguish between classes accross all thresholds)
    target_probability = pima_model.predict_proba(predictors_test)[:, 1]
    false_pos_rate, true_pos_rate, thresholds = roc_curve(target_test, target_probability)
    roc_auc = auc(false_pos_rate, true_pos_rate) # calculate AUC (area under curve)

    plt.figure()
    plt.plot(false_pos_rate, true_pos_rate, color='pink', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0,1], [0,1], color='green', linestyle="--", )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Proposed Model ROC Curve")
    plt.legend(loc="lower right")
    plt.show() # display proposed model ROC Curve graph

    # compute precision-recall curve (plots precision against recall at many probability thresholds)
    target_scores = pima_model.predict_proba(predictors_test)[:, 1]
    precision, recall, thresholds = precision_recall_curve(target_test, target_scores)
    pr_auc = auc(recall, precision)

    plt.figure()
    plt.plot(recall, precision, label=f'Precision-Recall Curve (AUC = {pr_auc:.2f})')
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.xlim(0,1)
    plt.ylim(0,1)
    plt.legend()
    plt.show() # display precision-recall curve graph

    # print classification report (accuracy, precision, recall, F1 score, support)
    print("\nProposed Model Classification Report:")
    print(classification_report(target_test, target_prediction))

    tn, fp, fn, tp = pima_cm.ravel() # return 1-D confusion matrix values from pima_cm

    print("\n\t\tProposed Model Metrics")

    # calculate PPV (proportion of predicted positives that are actually positive)
    precision = tp / (tp + fp)
    print("\nPositive Prediction Value: ", round(precision, 2))

    # calculate recall score (proportion of actual positives found)
    recall = tp / (tp + fn)
    print("\nSensitivity Score: ", round(recall, 2))

    # calculate specificity score (proportion of actual negatives found)
    specificity = tn / (tn+fp)
    print("\nSpecificity Score: ", round(specificity, 2))

    # calculate balanced accuracy score (averages recall across both classes equally)
    bal_accuracy = balanced_accuracy_score(target_test, target_prediction, sample_weight=None, adjusted=False)
    print("\nBalanced Accuracy Score: ", round(bal_accuracy, 2))

    # calculate log loss score (0 = model correctly predicted all outcomes with 100% confidence)
    model_log_loss = log_loss(target_test, target_probability)
    print("\nLog Loss Score: ", round(model_log_loss, 3))
    print("\n")

main()

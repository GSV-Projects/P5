import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_regression, r_regression, f_regression, SequentialFeatureSelector, RFE, RFECV
from sklearn.model_selection import TimeSeriesSplit, train_test_split
from sklearn.inspection import permutation_importance



def mutual(x_train: pd.DataFrame, x_test, y_train: pd.Series, threshold = 0.05):
    '''
    Measures dependencies for two variables. 
    It is equal to zero if and only if two random variables are independent, and higher values mean higher dependency.

    Args:
        model/estimator: The model to be executed on the feature selection method
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values
        threshold (int): what threshold of mutual information to keep a feature
        
    Returns:
        x__train (pd.dataframe): Dataframe for training data with updated columns, relative to features that have been selected
        x_test (pd.dataframe): Dataframe for test data with updated columns, relative to features that have been selected
    '''

    feature_group = [["weekday_sin", 'weekday_cos'], ['hour_sin', 'hour_cos']] # Groups sin and cos features to not delete on without the other

    
    mi_scores = mutual_info_regression(x_train, y_train) # Estimate the mutial information

    # Sorted list over importance of features
    mi_df = pd.DataFrame({'Feature': x_train.columns,'MI Score': mi_scores}).sort_values(by='MI Score',ascending=True)
    
    list = []

    # For loop that removes the features if its below a set threshold
    for index, row in mi_df.iterrows():
        if row['MI Score'] < threshold:
            # If the feature is a sin/cos feature, wait with dropping
            if row['Feature'] in feature_group[0] or row['Feature'] in feature_group[1]:
                list.append(row['Feature'])
            else:
                x_train.drop(columns=[row['Feature']], inplace=True)
                x_test.drop(columns=[row['Feature']], inplace=True)

    # Only drop a sin/cos feature if the corresponding feature would have been dropped
    if set(feature_group[0]).issubset(set(list)):
        x_train.drop(columns=["weekday_sin", 'weekday_cos'], inplace=True)
        x_test.drop(columns=["weekday_sin", 'weekday_cos'], inplace=True)

    if set(feature_group[1]).issubset(set(list)):
        x_train.drop(columns=['hour_sin', 'hour_cos'], inplace=True)
        x_test.drop(columns=["hour_sin", 'hour_cos'], inplace=True)

    print("list of features ranked in importance:")
    print(mi_df)

    return x_train, x_test

def sequential_selector(model, X_train, x_test, y_train):
    '''
    Applies sequential feature selection on a given model. And extracts a subset of the most meaningfull features.

    Args:
        model/estimator: The model to be executed on the feature selection method
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values
        
    Returns:
        x_selected_train (pd.dataframe): Dataframe for training data with updated columns, relative to features that have been selected
        x_selected_test (pd.dataframe): Dataframe for test data with updated columns, relative to features that have been selected
    '''
     # Sequential Feature Selection
    selector = SequentialFeatureSelector(
        estimator=model,
        n_features_to_select="auto",
        direction="forward",
        scoring="neg_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=5, test_size=96),
        n_jobs=-1,
        tol=0.001
    )

    # Fits the estimator on the current feature set, reads feature weights, removes step features.
    selector.fit(X_train, y_train)

    # Extract selected features
    selected_features = X_train.columns[selector.get_support()]

    # Transform training and test data
    x_selected_train = selector.transform(X_train)
    x_selected_test = selector.transform(x_test)

    # Display selected features
    print("Selected features:", list(selected_features))
    print("Number selected:", len(selected_features))

    return x_selected_train, x_selected_test


def permutation_selector(model, x_train, x_test, y_train, threshold = 0):
    '''
    Applies permutation importance on a model. It scores the importance of each feature, by randomly shuffling the values of a feature, to observe the degradation of the models performance.

    Args:
        model/estimator: The model to be executed on the feature selection method
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values
        threshold (int): what threshold of difference to keep a feature

        
    Returns:
        x_selected_train (pd.dataframe): Dataframe for training data with updated columns, relative to features that have been selected
        x_selected_test (pd.dataframe): Dataframe for test data with updated columns, relative to features that have been selected
    '''

    # Split the trainning data into a fitting and validation set.
    # 90% used to train a default* model and 10% used to calculate permutation importance
    x_fit, x_val, y_fit, y_val = train_test_split(x_train, y_train, test_size=0.1, shuffle=False)

    # Fit the model using the fitting set.
    model.fit(x_fit, y_fit)

    # Calculate permutation importance for the features on the validation set.
    r = permutation_importance(
        model, x_val, y_val,
        n_repeats=20
    )

    #for i in r.importances_mean.argsort()[::-1]:
        #print(f"{x_train.columns[i]:<14} "f"{r.importances_mean[i]:.3f}"f" +/- {r.importances_std[i]:.3f}", "\n")


    # Keep features whose importance exceeds the threshold
    selected_indices = r.importances_mean > threshold

    # Define groups of features that should always be selected together (cyclic features)
    linked_groups=(("hour_sin", "hour_cos"), ("weekday_sin", "weekday_cos"))
    # If any feature in a linked group is selected, select the whole group
    columns = list(x_train.columns) # Get the column/feature names
    for group in linked_groups: # Iterate through the linked groups
        group_idx = [columns.index(c) for c in group] # Find index of the sin/cos feature
        if any(selected_indices[i] for i in group_idx): # If one of them is true/over the threshold -> set both true
            for i in group_idx:
                selected_indices[i] = True

    # Apply the importance mask to both the trainning and testing est
    x_selected_train = x_train.iloc[:, selected_indices]
    x_selected_test = x_test.iloc[:, selected_indices]

    print(f"Selected {len(x_selected_train.columns)} of {len(columns)} features:")
    print(list(x_selected_train.columns))
    print("\n")

    # Return the training and test datasets containing only selected features.
    return x_selected_train, x_selected_test


def RFE_selector(model, x_train, x_test, y_train):
    '''
    Feature ranking with recursive feature elemination(RFE)

    Args:
        model/estimator: The model to be executed on the feature selection method
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values

    Returns:
        x_selected_train (pd.dataframe): Dataframe for training data with updated columns, relative to features that have been selected
        x_selected_test (pd.dataframe): Dataframe for test data with updated columns, relative to features that have been selected
    
    '''
    selector = RFE(
        estimator=model,
        step=1
    )

    # Fits the estimator on the current feature set, reads feature weights, removes step features.
    selector.fit(x_train, y_train) 

    # Get selected feature names
    selected_features = x_train.columns[selector.support_]

    # Keep as DataFrames
    x_selected_train = x_train[selected_features]
    x_selected_test = x_test[selected_features]

    # Print selected features
    print(f"Selected {len(selected_features)} features:")
    print(selected_features.tolist())

    return x_selected_train, x_selected_test


def RFECV_selector(model, x_train, x_test, y_train):
    '''
    Function for executing RFECV feature selection to a selected model

    Args:
        model/estimator: The model to be executed on the feature selection method
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values
        
    Returns:
        x_selected_train (pd.dataframe): Dataframe for training data with updated columns, relative to features that have been selected
        x_selected_test (pd.dataframe): Dataframe for test data with updated columns, relative to features that have been selected
    '''
    selector = RFECV(
        estimator=model,
        step=1,
        cv=TimeSeriesSplit(n_splits=3),
        scoring="neg_mean_absolute_error",
        min_features_to_select=1
    )

    # Fits the estimator on the current feature set, reads feature weights, removes step features.
    selector.fit(x_train, y_train) 

    # Get selected feature names
    selected_features = x_train.columns[selector.support_]

    # Keep as DataFrames
    x_selected_train = x_train[selected_features]
    x_selected_test = x_test[selected_features]

    # Print selected features
    print(f"Selected {len(selected_features)} features:")
    print(selected_features.tolist())

    return x_selected_train, x_selected_test
    
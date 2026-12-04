from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from utils.dataclean import dataClean
from utils.featureSelection import permutation_selector
from utils.hyperTuning import randomizedSearch_CV
from scipy.stats import randint, uniform
from sklearn.metrics import mean_squared_error


def random_forest(x_train, x_test, y_train):
    '''
    Function for running the pipeline for random forest. Feature selection -> Hyperparameter tuning

    Args:
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values

    Returns:
        fitted_model (): Fitted model after feature selection and hyperparameter tuning
        x_selected_test (pd.dataframe): Dataframe consisting of the test data with features selected
    
    '''

    # Baseline model to use
    RF = RandomForestRegressor()

    
    # Param distribution for hyperparameter tuning
    param_dist = {
        'n_estimators': randint(100, 500), # Trees in the forest
        'max_depth': [None, 10, 20, 30, 40, 50], # Max depth of the trees
        'min_samples_split': randint(2, 20), # Minimum samples required to make a split
        'min_samples_leaf': randint(1, 10), # Minimum amount of samples per leaf after a split
        'max_features': ['sqrt', 0.3], # The number of features to consider when splitting
        'max_samples': [0.6, 0.7, 0.8, 0.9, None], # The number of samples to use for each bootstrap sample
        'criterion': ['squared_error'], # Function to measure the best split
    }


    # Feature selection
    x_selected_train, x_selected_test = permutation_selector(RF, x_train, x_test, y_train)

    # Hyperparameter tuning using the param dictionary defined above
    fitted_model = randomizedSearch_CV(RF, param_dist, 20, x_selected_train, y_train)


    # Return the fitted model and the testing set
    return fitted_model, x_selected_test
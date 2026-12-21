from sklearn.ensemble import RandomForestRegressor
from src.codebase.utils.feature_selection import permutation_selector
from src.codebase.utils.hyper_tuning import randomized_search_CV
from scipy.stats import randint

def rf_runner(x_train, x_test, y_train):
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
    RF = RandomForestRegressor(random_state=42)

    lower_limit = int(x_train.shape[0] * 0.0025)
    upper_limit = int(x_train.shape[0] * 0.01)

    # Param distribution for hyperparameter tuning
    param_dist = {
        'n_estimators': [300], # Trees in the forest
        'max_depth': [None, 10, 20, 30, 40, 50], # Max depth of the trees
        "min_samples_split": randint(lower_limit, upper_limit), # Minimum samples required to make a split
        'min_samples_leaf': randint(lower_limit, upper_limit), # Minimum amount of samples per leaf after a split
        'max_features': ['sqrt', 0.3], # The number of features to consider when splitting
        'max_samples': [0.6, 0.7, 0.8, 0.9, None], # The number of samples to use for each bootstrap sample
        'criterion': ['squared_error'], # Function to measure the best split
        "random_state": [42],
    }

    # Feature selection
    print("Starting feature selection")
    x_selected_train, x_selected_test = permutation_selector(RF, x_train, x_test, y_train)

    # Hyperparameter tuning using the param dictionary defined above
    print("Starting hyperparameter tuning")
    fitted_model = randomized_search_CV(RF, param_dist, 20, x_selected_train, y_train)

    # Return the fitted model and the testing set
    return fitted_model, x_selected_test
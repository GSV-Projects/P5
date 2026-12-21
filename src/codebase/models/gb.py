import warnings
from sklearn.ensemble import GradientBoostingRegressor as GBR
from scipy.stats import loguniform, randint
from src.codebase.utils.feature_selection import permutation_selector
from src.codebase.utils.hyper_tuning import randomized_search_CV

def gb_runner(X_train, X_test, y_train):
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

    # Hides runtime-warnings from sklearn's extmath module
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

    # Creates a Gradient Boosting Regressor model
    model = GBR(random_state=42)

    # Initialize limit values for min_samples_split and min_samples_leaf hyperparameters, based on the size of the training dataset
    lower_limit = int(X_train.shape[0] * 0.0025)
    upper_limit = int(X_train.shape[0] * 0.01)

    # Param distribution for hyperparameter tuning.
    param_dist = {
        "loss": ["squared_error", "absolute_error"],
        "learning_rate": loguniform(1e-2, 1e-1),
        "n_estimators": [300],
        "max_depth": [None],
        "min_samples_split": randint(lower_limit, upper_limit),
        "min_samples_leaf": randint(lower_limit, upper_limit),
        "max_leaf_nodes": randint(6, 11),
        "random_state": [42]
    }

    print("Starting feature selection")
    x_selected_train, x_selected_test = permutation_selector(model, X_train, X_test, y_train)

    # Perform hyperparameter.
    print("Starting hyperparameter tuning")
    grid = randomized_search_CV(model, param_dist, 20, x_selected_train, y_train)

    return grid, x_selected_test
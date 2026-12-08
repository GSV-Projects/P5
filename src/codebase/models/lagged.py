import time
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score



class LaggedValueModel:
    '''
    Class that imitates a model object so we can predict using this model
    '''
    def __init__(self, lag_column):
        self.lag_column = lag_column

    def predict(self, X):
        return X[self.lag_column]


def lagged_value_model(x_train, x_test, y_train):
    '''
    Function for running the pipeline for random forest. Feature selection -> Hyperparameter tuning

    Args:
        x_train (pd.dataframe): Dataframe of the training data
        x_test (pd.dataframe): Dataframe of the test data
        y_train (pd.dataframe): Dataframe consisting of target values

    Returns:
        model (): Fitted model after feature selection and hyperparameter tuning
        x_test (pd.dataframe): Dataframe consisting of the test data with features selected
    
    '''
    start = time.time() # Save time spent to use as "mean_fit_time"
    model = LaggedValueModel("laggedDay") # Create a model object

    train_pred = x_train["laggedDay"] # Isolates the "laggedDay" feature in our trainning data
    train_true = y_train

    # Saves all the training data results in a dict for evaluation later
    model.cv_results_ = {
        "mean_train_mse": [-mean_squared_error(train_true, train_pred)],
        "mean_train_mae": [-mean_absolute_error(train_true, train_pred)],
        "mean_train_r2": [r2_score(train_true, train_pred)],
        "mean_fit_time": [time.time() - start],
    }
    model.best_index_ = 0 # Placeholder value since we do not get a best index
    model.best_params_ = {} # Placeholder value since there are no best params

    return model, x_test
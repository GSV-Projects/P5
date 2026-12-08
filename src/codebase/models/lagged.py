import time
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils.data_clean import data_clean


class LaggedValueModel:
    def __init__(self, lag_column):
        self.lag_column = lag_column

    def predict(self, X):
        return X[self.lag_column]


def lagged_value_model(x_train, x_test, y_train):
    start = time.time()
    model = LaggedValueModel("laggedDay")

    train_pred = x_train["laggedDay"]
    train_true = y_train

    model.cv_results_ = {
        "mean_train_mse": [-mean_squared_error(train_true, train_pred)],
        "mean_train_mae": [-mean_absolute_error(train_true, train_pred)],
        "mean_train_r2": [r2_score(train_true, train_pred)],
        "mean_fit_time": [time.time() - start],
    }
    model.best_index_ = 0
    model.best_params_ = {}

    return model, x_test
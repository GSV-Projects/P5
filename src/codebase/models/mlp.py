# importing modules and packages
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neural_network._multilayer_perceptron import MLPRegressor as MLP
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from scipy.stats import loguniform
from src.codebase.utils.hyperTuning import randomizedSearch_CV
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

# Se 3.2.1 er dette ikke kun ét param_grid?
param_grid = {
        'alpha': [0.001, 0.002, 0.003],
        'learning_rate_init': [0.01, 0.02, 0.03],
        "learning_rate": ['adaptive'],
        "hidden_layer_sizes": [
                (32,), (64,), (128,),
                (64, 32), (128, 64), (128, 64, 32),
        ],
        "max_iter": [10000]
    }

param_dist = {
    "activation": ["relu"],
    "learning_rate": ['adaptive'],
    "solver": ["adam"],
    "shuffle": [False],
    "random_state": [43],
    "beta_1": [0.9],                                # leave adam defaults
    'max_iter': [100],
    "verbose": [False],
    "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
    "batch_size": [64, 128],
    "learning_rate_init": loguniform(5e-4, 1e-2),
    "alpha": loguniform(1e-5, 1e-2),
}

# Function that reads the csv-file, and filters out entreis, where either generates or consumed is NaN.
def read_file(file):
    df = pd.read_csv(file, parse_dates=["timestamp"])
    filtered_df = df[df[['generated_kW', 'consumed_kW']].notnull().all(axis=1)]
    return filtered_df

# Function that takes the df, providing timestamps as indexes, and extracts only for the given node. 
# Furthermore, it calculates the active power and puts it in a separate df, so we can use it later.
def setup(dataframe, node):
    dataframe = dataframe.set_index("timestamp")
    dataframe = dataframe[dataframe["gridElementId"] == node]
    active_power = dataframe['consumed_kW'] - dataframe['generated_kW']
    return dataframe, active_power

# Function that performs splitting on the df, to get train/test data.
def preprocessing(dataframe, active_power):
    y = active_power
    x = pd.DataFrame({
        "hour": dataframe.index.hour + dataframe.index.minute / 60,
        "dayofweek": dataframe.index.day_of_week,
    }, index=dataframe.index)

    print(dataframe.index.day_of_week)
    # creating train and test sets
    # Her skal vi nok bruge time series split istedet for da det bare givet meget bedre mening for vores data
    X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=101, shuffle=False)
    
    return X_train, X_test, y_train, y_test

# 
def model(X_train, X_test, y_train, y_test):
    # Hides runtime-warnings from sklearn's extmath module
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

    # Ceates a MLP model
    model = MLP()

    # Get a scaler, that normalizes the X-values
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)   # fit on train only
    X_test_s = scaler.transform(X_test)         # reuse train statistics

    #grid = gridSearch_CV(model, param_grid, X_train_s, y_train)
    grid = randomizedSearch_CV(model, param_dist, 24, X_train_s, y_train)

    # Print the best hyperparameters and corresponding cross validation MSE score (negated)
    #print("Training: Best parameters for randomized search:", grid.best_params_)

    # Evaluate the model on the test set
    best_mlp = grid.best_estimator_

    return grid, X_test_s
    
    # making predictions only passing the independent variables in (the set X)
    predictions = best_mlp.predict(X_test_s)

    print("Final parameters for the model: " + str(best_mlp.get_params()))

    best = grid.best_index_
    train_mse = -grid.cv_results_["mean_train_mse"][best]
    print("CV training MSE (best estimator):", train_mse)
    train_rmse = np.sqrt(train_mse)
    print("CV training RMSE (best estimator):", train_rmse)
    train_r2 = grid.cv_results_["mean_train_r2"][best]
    print("CV training R² (best estimator):", train_r2)
    train_mae = -grid.cv_results_["mean_train_mae"][best]
    print("CV training MAE (best estimator):", train_mae)

    plt.plot(best_mlp.loss_curve_)
    plt.show()

    print("Held-out test R²:", best_mlp.score(X_test_s, y_test))
    print("Test: MSE:", mean_squared_error(y_test, predictions))
    print("Test RMSE:", np.sqrt(mean_squared_error(y_test, predictions)))
    print("Test MAE:", mean_absolute_error(y_test, predictions))

def main():
    nodes = [26, 27, 28, 29, 32, 34, 35, 36, 37, 43, 44]
    df = read_file('src/data/PowerMeasurement2025.csv')
    dataframe, active_power = setup(df, 32)
    X_train, X_test, y_train, y_test = preprocessing(dataframe, active_power)
    model(X_train, X_test, y_train, y_test)

#main()
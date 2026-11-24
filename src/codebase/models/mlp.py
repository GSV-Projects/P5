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
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import cross_validate
from codebase.utils.hyperTuning import gridSearch_CV, randomizedSearch_CV
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

# Se 3.2.1 er dette ikke kun ét param_grid?
param_grid = {
        'alpha': [0.001, 0.002, 0.003],
        'learning_rate_init': [0.01, 0.02, 0.03],
        'hidden_layer_sizes': [(64, 32), (64,16),(16,8)],
        'max_iter': [1000, 2000]
    }

param_dist = {
    "hidden_layer_sizes": [
        (32,), (64,), (128,),
        (64, 32), (128, 64), (128, 64, 32),
    ],
    "activation": ["relu", "tanh"],
    "solver": ["adam"],
    "alpha": loguniform(1e-6, 1e-1),               # L2 regularization
    "learning_rate_init": loguniform(1e-4, 1e-2),
    "batch_size": [32, 64, 128, 256],
    "beta_1": [0.9],                                # leave adam defaults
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

# Function that creates a scatterplot, modeling active power over time, one point per entry.
def scatter_plot(active_power, df):
    sns.scatterplot(x='timestamp', y=active_power, data=df)
    plt.show()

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
    x, y, test_size=0.3, random_state=101)
    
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

    grid = gridSearch_CV(model, param_grid, X_train_s, y_train)
    
    # Print the best hyperparameters and corresponding accuracy score
    print("Best Hyperparameters: ", grid.best_params_)
    print("Best Accuracy Score: {:.2f}%".format(grid.best_score_ * 100))

    # Tilføj noget CROSS VAL SCORE
    scores = cross_val_score(model, X_train_s, y_train, cv=5)
    scores2 = cross_validate(model, X_train_s, y_train)
    print("scores")
    print(scores2)
    
    # Evaluate the model on the test set
    best_mlp = grid.best_estimator_
    test_accuracy = best_mlp.score(X_test_s, y_test)
    print("Test Accuracy: {:.2f}%".format(test_accuracy * 100))

    # making predictions only passing the independent variables in (the set X)
    predictions = best_mlp.predict(X_test_s)

    print("Parameters for the model: " + str(best_mlp.get_params()))

    plt.plot(best_mlp.loss_curve_)
    plt.show()

    # model evaluation
    print('mean_squared_error : ', 0.5*mean_squared_error(y_test, predictions))
    print('mean_absolute_error : ', mean_absolute_error(y_test, predictions))

def main():
    nodes = [26, 27, 28, 29, 32, 34, 35, 36, 37, 43, 44]
    df = read_file('src/data/PowerMeasurement2025.csv')
    dataframe, active_power = setup(df, 32)
    #scatter_plot(active_power, dataframe)
    X_train, X_test, y_train, y_test = preprocessing(dataframe, active_power)
    model(X_train, X_test, y_train, y_test)

main()
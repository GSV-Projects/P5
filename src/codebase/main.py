from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from utils.data_clean import data_clean
from models.mlp import mlp_runner
from models.gb import gb_runner
from models.rf import rf_runner
from models.lagged import lagged_value_model
import numpy as np

import matplotlib.pyplot as plt
import pandas as pd

# Add key value pairs to this dictionary, if more models are to be added to the pipeline
model_runners = {"MLP": mlp_runner, "RF": rf_runner, "GB": gb_runner, "Lagged": lagged_value_model} # Dictionary where the key is a models identifier (name) and the value is the function object for the ML model acquired through import from the ML Python file.  

def evaluate_model_performance(trained_model, X_test, y_test):
    '''
    Function to be used for gathering training and testing results, inside of a Python dictionary, which later can be used for model evaluation.

    Args:
        trained_model: containing the most optimal hyperparameters found by `RandomizedSearchCV()`.
        X_test: pandas dataframe object (2D matrix) containing testing part of the dataset excluding the target column, to be used for model prediction.
        y_test: pandas dataframe object (1D matrix, column) containing the target column to be used in evaluation scoring.

    Returns:
        dictionary: containing evaluation metrics from the training and testing phase of the machine learning models.
    '''

    prediction = trained_model.predict(X_test) # Model prediction on the test data
    cv_results = trained_model.cv_results_     # Evaluation metrics from training for all the trained models, to find the best models entries use "best_index" 
    best_index = trained_model.best_index_     # Best trained models index for CV results

    # The best models hyperparameter combination and its evaluation (for training) metrics extraction inside of the CV results dictionary
    best_params = trained_model.best_params_
    train_mse = -cv_results["mean_train_mse"][best_index]  
    train_rmse = np.sqrt(train_mse)
    train_mae = -cv_results["mean_train_mae"][best_index]
    train_r2 = cv_results["mean_train_r2"][best_index]
    mean_fit_time = cv_results["mean_fit_time"][best_index] # measured in seconds
    
    # The best models evaluation metrics on how it performed during the testing phase
    test_mse = mean_squared_error(y_test, prediction)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, prediction)
    test_r2 = r2_score(y_test, prediction)

    # The selected features
    selected_features = list(X_test.columns)


    # Return the results in a dictionary, which can be indexed in later, using the models identifier, specified in the global "model_runners" variable
    return {
        "best_params": best_params,
        "cv_training_mse": train_mse,
        "cv_training_rmse": train_rmse,
        "cv_training_mae": train_mae,
        "cv_training_r2": train_r2,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "mean_fit_time": mean_fit_time,
        "selected_features": selected_features,
        "prediction": prediction,
    }

def out_performing_model(results):
    '''
    Function which will locate the model with the most accurate predictions based on the root mean squared value found in the testing phase.

    Args:
        results: nested Python dictionary, where the outer part of the dictionary contains the model_runners identifiers like, `mlp`, `gb` & `rf`. The inner part of the dictionary are Python dictionaries for each model containing its hyperparameters and evaluation metrics.

    Returns:
        tuple: with the best performing models identifier (name) and its associated root mean squared value on the test set (test_rmse).
    '''

    name, metrics = min(results.items(), key=lambda kv: kv[1]["test_rmse"])  # Find the minimum value for test_rmse by iterating over the dictionary (.items()) and with that also locating the name of which model holds that value.
                                                                             # kv[1] defines that you will look inside of the inner part of the dictionary, this is where the values of the parameters lie. kv stands for keyvalue.
                                                                             # for reference: https://realpython.com/ref/builtin-functions/min/
    return name, metrics["test_rmse"]

def run_pipeline(list_of_dataframse):  
    '''
    The primary function of handling our pipeline for training and testing the machine learning models. 
    This function is responsible for calling the different machine learning model functions with `runner()`, that handle feature selection, best hyperparameter extraction and training of the respective model.
    Once this function retrieves the estimator with the best hyperparameters and test set containing the most important features, it will utilize another helper function, `evaluate_model_performance()`, which as the name states, handles the evaluation metrics of the models performance.

    Args:
        list_of_dataframes: list of Pandas dataframe objects, where each index contains feature values as well as the target values for that specific node.

    Returns:
        dictionary: nested Python dictionary, where the outer part of the dictionary contains the model_runners identifiers like, `mlp`, `gb` & `rf`. The inner part of the dictionary are Python dictionaries for each model containing its hyperparameters and evaluation metrics.
    '''
    
    df = list_of_dataframse[1]          # Change this with grouping of nodes when needed. This node is currently node 32
    y = df["Active_power"]              # lower case representing a singe column
    X = df.drop("Active_power", axis=1) # Capitol X for representing a 2D matrix

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42, shuffle=False) # Splitting the data in 90% training data and 10% test data. Shuffle has been set to false which is needed for time series data.
    
    # Loops through each models training and prediction and returns the evaluated results in a nested Python dictionary
    results = {}
    for name, runner in model_runners.items():
        trained_model, x_selected_test = runner(X_train, X_test, y_train)
        results[name] = evaluate_model_performance(trained_model, x_selected_test, y_test)
    return results, y_test


def plot_predictions(results, y_test, start=0, end=672):
    plt.figure(figsize=(14, 6))

    # Actual values
    plt.plot(y_test.values, label="Actual", color="black", linewidth=2)

    # Predictions from each model
    for name, metrics in results.items():
        prediction = metrics["prediction"]

        # Some models (e.g. Lagged) may return fewer rows, so they start later
        first_sample = len(y_test) - len(prediction)
        x = range(first_sample, len(y_test))

        plt.plot(x, prediction, label=name, alpha=0.8)

    # Only show the chosen part of the test set
    plt.xlim(start, end)

    # Ticks show the sample number with its timestamp underneath
    tick_positions = np.linspace(start, min(end, len(y_test) - 1), 9, dtype=int)
    tick_labels = [
        y_test.index[pos].strftime('%Y-%m-%d\n%H:%M')
        for pos in tick_positions
    ]
    plt.xticks(tick_positions, tick_labels, fontsize=8)

    plt.xlabel("Timestamp")
    plt.ylabel("Active power")
    plt.title("Actual vs. predicted active power")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    list_of_dataframes = data_clean()
    performance_results, y_test = run_pipeline(list_of_dataframes)
    best_name, best_rmse = out_performing_model(performance_results)

    # Print evaluation results for each model
    for model_name, metrics in performance_results.items():
        print("\n" + "=" * 60)
        print(f"Evaluation results for model: {model_name}")
        print("=" * 60)

        # Best hyperparameters
        print("\nBest hyperparameters:")
        for param, value in metrics["best_params"].items():
            print(f"  {param}: {value}")

        # Selected features
        print("\nSelected features:")
        print(f"Selected features: {metrics['selected_features']}")

        # Training metrics (cross-validation)
        print("\nTraining performance (Cross-validation):")
        print(f"  MSE:       {metrics['cv_training_mse']:.4f}")
        print(f"  RMSE:      {metrics['cv_training_rmse']:.4f}")
        print(f"  MAE:       {metrics['cv_training_mae']:.4f}")
        print(f"  R²:        {metrics['cv_training_r2']:.4f}")

        # Testing metrics
        print("\nTesting performance:")
        print(f"  MSE:       {metrics['test_mse']:.4f}")
        print(f"  RMSE:      {metrics['test_rmse']:.4f}")
        print(f"  MAE:       {metrics['test_mae']:.4f}")
        print(f"  R²:        {metrics['test_r2']:.4f}")

        # Training time
        print(f"\nMean fit time: {metrics['mean_fit_time']:.4f} seconds")

    # Best performing model
    print("\n" + "=" * 60)
    print(f"Best model: {best_name}")
    print(f"Test RMSE:  {best_rmse:.4f}")
    print("=" * 60)

    plot_predictions(performance_results, y_test, start=320, end=525)   


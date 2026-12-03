from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.codebase.utils.dataclean import dataClean
from src.codebase.models.mlp import mlp_runner
import numpy as np

model_runners = {"mlp": mlp_runner} 

# Function that predicts with the given model and evaluates performance both in CV training and testing of the model
def evaluate(trained_model, X_test, y_test):
    prediction = trained_model.predict(X_test)
    cv_results = trained_model.cv_results_
    best_index = trained_model.best_index_

    print(cv_results["mean_train_mse"][best_index])

    best_params = trained_model.best_params_
    train_mse = -cv_results["mean_train_mse"][best_index]
    train_rmse = np.sqrt(train_mse)
    train_mae = -cv_results["mean_train_mae"][best_index]
    train_r2 = cv_results["mean_train_r2"][best_index]

    test_mse = mean_squared_error(y_test, prediction)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, prediction)
    #test_r2 = trained_model.r2_score(y_test, prediction)
                                
    return {
        "best_params": best_params,
        "cv_training_mse": train_mse,
        "cv_training_rmse": train_rmse,
        "cv_training_mae": train_mae,
        "cv_training_r2": train_r2,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_mae": test_mae
    }

def out_performing_model(results_models):
    return max(results_models[0][0])

# Pipeline function
def run_pipeline():
    # Preprocessing of the data. Can also be moved outside of the run_pipeline function in the bottom of this python file.
    dfs = dataClean()
    df = dfs[5] # Change this with grouping of nodes when needed. This node is currently node 32
    y = df["Active_power"]
    x = df.drop("Active_power", axis=1)

    # Splitting the data
    X_train, X_test, y_train, y_test = train_test_split(
            x, y, test_size=0.1, random_state=42, shuffle=False)

    # Loops through each model training and prediction and returns the evaluated results in results dict
    results = {}
    for name, runner in model_runners.items():
        trained_model, X_test = runner(X_train, X_test, y_train)
        results[name] = evaluate(trained_model, X_test, y_test)
    return results

# Runs everytime main is ran or when the project has an exe file and exe file is run
if __name__ == "__main__":
    results = run_pipeline()
    print(results)
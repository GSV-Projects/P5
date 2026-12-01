from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.codebase.utils.dataclean import dataClean
from src.codebase.models.mlp import model
from sklearn.preprocessing import StandardScaler
import numpy as np

model_runners = {"mlp": model}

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
    test_r2 = trained_model.score(X_test, y_test)

    #print("Best parameters:", best_params)
    #print("CV training MSE:", train_mse)
    #print("CV training RMSE:", train_rmse)
    #print("CV training MAE:", train_mae)
    #print("CV training R2:", train_r2)
    #print("Test: MSE:", mean_squared_error(y_test, prediction))
    #print("Test RMSE:", np.sqrt(mean_squared_error(y_test, prediction)))
    #print("Test MAE:", mean_absolute_error(y_test, prediction))
    #print("Test R2:", trained_model.score(X_test, y_test))
                                
    return {
        "best_params": best_params,
        "cv_training_mse": train_mse,
        "cv_training_rmse": train_rmse,
        "cv_training_mae": train_mae,
        "cv_training_r2": train_r2,
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2
    }

def run_pipeline(df):
    y = df["Active_power"]
    x = df.drop("Active_power", axis=1)

    # Splitting the data
    X_train, X_test, y_train, y_test = train_test_split(
            x, y, test_size=0.1, random_state=101, shuffle=False)

    results = {}
    for name, runner in model_runners.items():

        if (name == "mlp"):
            trained_model, X_test = runner(X_train, X_test, y_train, y_test)
        else:
            trained_model = runner(X_train, X_test, y_train, y_test)
        results[name] = evaluate(trained_model, X_test, y_test)

    return results


if __name__ == "__main__":
    # Preprocessing of the data
    dfs = dataClean()
    df = dfs[5] # Change this with grouping of nodes when needed. This node is currently node 32
    results = run_pipeline(df)
    print(results)
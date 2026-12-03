from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.codebase.utils.dataclean import dataClean
from src.codebase.models.mlp import mlp_runner
import numpy as np

model_runners = {"mlp": mlp_runner} 

# Function that predicts with the given model and evaluates performance both in CV training and testing of the model
def evaluate(trained_model, X_test, y_test):
    '''
    Function for calling the randomized search algorithm which is provided by scikit-learn. 
    The `RandomizedSearchCV()` function will find the optimal hyperparameters for a ML model, given a parameter distribution input.
    The algorithm will try a fixed number of random hyperparameter combinations.

    Args:
        model: scikit-learn estimator.
        params: parameter distribution for the estimator.
        set_candidates: The amount of combinations, `n_iter`, that the algorithm will try.
        training_data: The training dataframe (feature columns).
        training_targets: The training targets dataframe (active power column).

    Returns:
        estimator: the best estimator found in training fitted on the whole training dataset, `training_data` and `training_targets`.
    '''

    prediction = trained_model.predict(X_test) # Model prediction on the 10% test data
    cv_results = trained_model.cv_results_     # Evaluation metrics from training for all the trained models, to find the best models entries use "best_index" 
    best_index = trained_model.best_index_     # Best trained models index for CV results

    # The best models hyperparameter combination and its evaluation (for training) metrics extraction inside of the CV results dictionary
    best_params = trained_model.best_params_
    train_mse = -cv_results["mean_train_mse"][best_index]  
    train_rmse = np.sqrt(train_mse)
    train_mae = -cv_results["mean_train_mae"][best_index]
    train_r2 = cv_results["mean_train_r2"][best_index]
    
    # The best models evaluation metrics on how it performed during testing phase
    test_mse = mean_squared_error(y_test, prediction)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, prediction)
    test_r2 = r2_score(y_test, prediction)

                                
    # Return the results in a dictionary, which can be indexed in later using the models identifier, specified in the "model_runners" variable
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

def out_performing_model(results_models):
    # Pick the model with the lowest test RMSE and return its name and RMSE

    # https://realpython.com/ref/builtin-functions/min/
    # finds the minimum value of test_rmse by iterating over the dictionary (.items()) and finding the name and the value for which one is the lowest.
    # kv[1] explains that you will look inside of the inner part of the dictionary, this is where the values of the parameters lie. kv = keyvalue
    name, metrics = min(results_models.items(), key=lambda kv: kv[1]["test_rmse"])
    return name, metrics["test_rmse"]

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
    best_name, best_rmse = out_performing_model(results)
    print(f"Best model: {best_name}, test RMSE = {best_rmse:.2f}") # Just for printing purposes


    # For next time: write comments and finish this shit
    # Skal nok også lige undersøge færdig om vi faktisk skal benytte os af R2 værdien
    # Husk ikke at brug R2 værdien til at compare forskellige predictions over forskellige noder. Den er relativ til magnitude for noder. Dermed giver det kun mening hvis man bruger R2 til kontekt mellem træning og testing indenfor en node
    # ses søndag
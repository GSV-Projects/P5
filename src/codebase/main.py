import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from src.codebase.utils.data_clean import data_clean
from src.codebase.models.mlp import mlp_runner
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network._multilayer_perceptron import MLPRegressor as MLP
from src.codebase.utils.feature_selection import permutation_selector
from src.codebase.models.gb import gb_runner
from src.codebase.models.rf import rf_runner
from src.codebase.models.lagged import lagged_value_runner
from src.codebase.utils.nodegrouping.group_nodes import group_nodes
# Add key value pairs to this dictionary, if more models are to be added to the pipeline
model_runners = {"RF": rf_runner} # Dictionary where the key is a models identifier (name) and the value is the function object for the ML model acquired through import from the ML Python file.  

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
    translator = {
    25: 0, 26: 1, 27: 2, 28: 3, 29: 4,
    32: 5, 34: 6, 35: 7, 36: 8, 37: 9,
    43: 10, 44: 11
    }

    grouper = group_nodes(
                dataset=list_of_dataframes,
                magnitude_measure="pairwise_mean",
                spearman_threshold=0.7,
                max_distance_magnitude=25
                )

    groups = grouper.return_groups()

    for keys, values in groups.items():
        if len(values) == 1:
            continue
        print("Beginning training on group: ", groups[keys])
        X_train_g, y_train_g, X_test_g = grouper.return_training_data(groups=groups, iteration=keys) # Get combined training data
        print("Grouping done... begin feature select")

        model = MLP(random_state=42)                                                                    # Instantiate model
        # Get a scaler, that normalizes the X-values
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")       # sets the output to being a pandas datafram instead of numpy array
        X_train_s = scaler.fit_transform(X_train_g)   # fit on train only

        x_selected_train = permutation_selector(model, X_train_s, X_test_g, y_train_g)[0]               # Remove features from train_x
        print("Feature select done... begin training")
        trained_model = mlp_runner(model, x_selected_train, y_train_g)                                   # Fit the model using feature selected training data and combined y_train -> To get general model for multiple nodes.
        print("Model trained done")
        for i in values:                                                                             # Iterate through every node in group
            print("Evaluate on node: ", i)
            df = list_of_dataframse[translator[i]]                                                   # Current df for node we want to predict 
            y = df["Active_power"]                                                                   # lower case representing a singe column
            X = df.drop("Active_power", axis=1)                                                      # Capitol X for representing a 2D matrix

            uu_x, X_test, uu_y, y_test = train_test_split(X, 
                                                          y, 
                                                          test_size=0.1, 
                                                          random_state=42, 
                                                          shuffle=False)
                                                                                       # Do 90/10 datasplit on current node. Only store X_test and Y_test
            X_test_s = scaler.transform(X_test)         # reuse train statistics
            x_selected_test = permutation_selector(model, X_train_g, X_test_s, y_train_g)[1]              # Do permutation select with combined X_train and Y_train to unsure same features removed. Only store X_selected test.
            print("2nd feature done")
            result = evaluate_model_performance(trained_model, x_selected_test, y_test)              # Calculate scores for combined model on current node test x and test y
            print(f'node {i}')
            print(f'MSE {result["test_mse"]}')
            print(f'RMSE {result["test_rmse"]}')
            print(f'MAE {result["test_mae"]}')
            print(f'R^2 {result["test_r2"]}')
            print(f'Features {result["selected_features"]}')
            print(f'Training time {result["mean_fit_time"]}')
    
 # Splitting the data in 90% training data and 10% test data. Shuffle has been set to false which is needed for time series data.
        
        # Loops through each models training and prediction and returns the evaluated results in a nested Python dictionary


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
    #best_params = trained_model.best_params_
    #train_mse = -cv_results["mean_train_mse"][best_index]  
    #train_rmse = np.sqrt(train_mse)
    #train_mae = -cv_results["mean_train_mae"][best_index]
    #train_r2 = cv_results["mean_train_r2"][best_index]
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
        "test_mse": test_mse,
        "test_rmse": test_rmse,
        "test_mae": test_mae,
        "test_r2": test_r2,
        "mean_fit_time": mean_fit_time,
        "selected_features": selected_features,
    }

def best_performing_model(performance_dict):
    '''
    Function which will locate the model with the most accurate predictions based on the root mean squared value found in the testing phase.

    Args:
        performance_dict: nested Python dictionary, where the outer part of the dictionary contains the model_runners identifiers like, `mlp`, `gb` & `rf`. The inner part of the dictionary are Python dictionaries for each model containing its hyperparameters and evaluation metrics.

    Returns:
        tuple: with the best performing models identifier (name) and its associated root mean squared value on the test set (test_rmse).
    '''

    name, metrics = min(performance_dict.items(), key=lambda kv: kv[1]["test_rmse"])  # Find the minimum value for test_rmse by iterating over the dictionary (.items()) and with that also locating the name of which model holds that value.
                                                                             # kv[1] defines that you will look inside of the inner part of the dictionary, this is where the values of the parameters lie. kv stands for keyvalue.
                                                                             # for reference: https://realpython.com/ref/builtin-functions/min/
    return name, metrics["test_rmse"]

def visualize_performance(performance_dict, best_name):
    ''' 
    Function will plot a performance graph on training data vs validation data to determine how the outperforming ML model is fitted.
    
    Args:
        performance_dict: nested Python dictionary, where the outer part of the dictionary contains the model_runners identifiers like, `mlp`, `gb` & `rf`. The inner part of the dictionary are Python dictionaries for each model containing its hyperparameters and evaluation metrics.
        best_name: the key of the best performing model from the performance dictionary.
    '''

    cv_results = performance_dict[best_name]["cv_results"] # Extracting the original CV results found from cross-validation
    best_index = performance_dict[best_name]["best_index"] # Extracting the best_index, for the best model with its cominbation of hyperparameters, from cross-validation

    # Iterates the CV results dictionary and gathers points for each value for the training MSE value found in each split. Used for plottig purposes.
    train_mse = [
        np.sqrt(-cv_results[f"split{i}_train_mse"][best_index])
        for i in range(8)
    ]

    # Iterates the CV results dictionary and gathers points for each value for the testing/validation MSE value found in each split. Used for plottig purposes.
    validation_mse = [
        np.sqrt(-cv_results[f"split{i}_test_mse"][best_index])
        for i in range(8)
    ]

    # x-axis values
    folds = range(1, 9)

    # Pyplot plotting
    plt.figure(figsize=(10, 6))
    plt.plot(folds, train_mse, marker="o", label="Training RMSE")
    plt.plot(folds, validation_mse, marker="o", label="Validation RMSE")
    plt.xlabel("TimeSeriesSplit Fold")
    plt.ylabel("RMSE")
    plt.title("Training vs Validation RMSE")
    plt.xticks(folds)
    plt.legend(title="Model Performance", loc="best")

def performance_print_all_models(performance_dict):
    ''' 
    Function with purpose of printing evaluation metrics for all models.
    
    Args:
        performance_dict: nested Python dictionary, where the outer part of the dictionary contains the model_runners identifiers like, `mlp`, `gb` & `rf`. The inner part of the dictionary are Python dictionaries for each model containing its hyperparameters and evaluation metrics.
    '''

    # Print evaluation results for each model
    for model_name, metrics in performance_dict.items():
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
    
if __name__ == "__main__":
    list_of_dataframes = data_clean()                                       # Cleans the data
    run_pipeline(list_of_dataframes)                  # Runs the pipeline
    #best_name, best_rmse = best_performing_model(performance_results)       # Locates the best performing ML model
    #visualize_performance(performance_results, best_name)                   # Visualize performance of best ML model with Pyplot (used to determine fitting)
    #performance_print_all_models(performance_results)                       # Prints performance evaluation metrics of all models

    # Best performing model (to give to GridData)
    #print("\n" + "=" * 60)
    #print(f"Best model: {best_name}")
    #print(f"Test RMSE:  {best_rmse:.4f}")
    #print("=" * 60)
    #plt.show()
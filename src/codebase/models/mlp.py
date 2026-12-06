# importing modules and packages
import warnings
from sklearn.neural_network._multilayer_perceptron import MLPRegressor as MLP
from sklearn.preprocessing import StandardScaler
from scipy.stats import loguniform
from utils.hyperTuning import randomizedSearch_CV
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

param_dist = {
    # "loss":                                       # might not need to include, default is SE anw, but understand half-SE
    "hidden_layer_sizes": [(64,), 
                           (128,), 
                           (64, 32), 
                           (128, 64)],              ## research options
    # "activation": ["relu"],                       # chosen based on theory - delete (is default)
    "solver": ["adam"],                             # yes pls (best guy around, optimizes for 2 moment vectors)
    "alpha": loguniform(1e-5, 1e-2),                ## should be a distribution
    "batch_size": [1, 2, 4, 8, 50, 56, 60, 64, 70],                        ## look into significance and number options 
    # "learning_rate": ['adaptive'],                # delete (because its only for sgd) 
    "learning_rate_init": loguniform(5e-4, 1e-2),   ## should be a distribution
    'max_iter': [100],                              ## maybe research the impact more vs less epochs make
    "shuffle": [False],                             # yes pls (timeseries)
    "random_state": [42],                           # yes pls (arbitrary)
    # "tol":                                        # might be relevant to save time on runs
    # "verbose": [False],                           # whatever - delete (is default)
    # "beta_1": [0.9],                              # used when solver adam - can just be default
    # "beta_":                                      # used when solver adam - can just be default
}

def mlp_runner(X_train, X_test, y_train):
    # Hides runtime-warnings from sklearn's extmath module
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

    # Ceates a MLP model
    model = MLP()

    # Get a scaler, that normalizes the X-values
    scaler = StandardScaler()
    scaler.set_output(transform="pandas")       # sets the output to being a pandas datafram instead of numpy array
    X_train_s = scaler.fit_transform(X_train)   # fit on train only
    X_test_s = scaler.transform(X_test)         # reuse train statistics

    # Make feature selection here

    #grid = gridSearch_CV(model, param_grid, X_train_s, y_train)
    grid = randomizedSearch_CV(model, param_dist, 24, X_train_s, y_train)

    return grid, X_test_s

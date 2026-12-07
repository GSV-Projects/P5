# importing modules and packages
import warnings
from sklearn.neural_network._multilayer_perceptron import MLPRegressor as MLP
from sklearn.preprocessing import StandardScaler
from scipy.stats import loguniform
from src.codebase.utils.hyperTuning import randomizedSearch_CV
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

param_dist = {
    "hidden_layer_sizes": [(64,), 
                           (128,), 
                           (64, 32), 
                           (128, 64)],              ## research options
    "solver": ["adam"],                             # yes pls (best guy around, optimizes for 2 moment vectors)
    "alpha": loguniform(1e-4, 1e-2),                ## should be a distribution - adam default 1e-3
    "batch_size": ["auto"],                        ## look into significance and number options 
    "learning_rate_init": loguniform(5e-4, 1e-2),   ## should be a distribution
    'max_iter': [100],                              ## maybe research the impact more vs less epochs make
    "shuffle": [False],                             # yes pls (timeseries)
    "random_state": [42],                           # yes pls (arbitrary)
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
    grid = randomizedSearch_CV(model, param_dist, 12, X_train_s, y_train)

    return grid, X_test_s

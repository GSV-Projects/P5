# importing modules and packages
import warnings
from sklearn.neural_network._multilayer_perceptron import MLPRegressor as MLP
from src.codebase.utils.feature_selection import permutation_selector
from sklearn.preprocessing import StandardScaler
from scipy.stats import loguniform
from src.codebase.utils.hyper_tuning import randomizedSearch_CV
warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

param_dist = {
    "hidden_layer_sizes": [(8,),        # 8^1
                           (16,),       # 8^2
                           (32,),       # 8^3
                           (64,),       # 8^4
                           (128,),      # 8^5
                           (256,),      # 8^6
                           (512,)       # 8^7
                           ],             
    "alpha": loguniform(1e-5, 1e-1),
    "batch_size": ["auto"],
    "learning_rate_init": loguniform(5e-4, 1e2),
    "shuffle": [False],
    "random_state": [42],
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

    # Feature selection
    x_selected_train, x_selected_test = permutation_selector(MLP, X_train_s, X_test_s, y_train)

    print("scaling")
    print(x_selected_train)
    print(x_selected_test)

    #grid = gridSearch_CV(model, param_grid, X_train_s, y_train)
    grid = randomizedSearch_CV(model, param_dist, 12, x_selected_train, y_train)

    return grid, x_selected_test

# Scaling skal fixes sådan at koden virker. Snak med David og Gakki hvis der er behov for at forstå hvordan feature selection virker
# Undersøg om scaling skal ske på target kolonnen (active power) eller om dette er lige meget. Hvis det skal med skal det self skrives om sammen med den anden scaling der sker med input features samt implementeres i koden.
# Skriv omkring det i overleaf under kommentaren! Rigtig god dag.
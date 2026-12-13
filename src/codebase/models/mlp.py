# importing modules and packages
import warnings
from sklearn.neural_network._multilayer_perceptron import MLPRegressor as MLP
from sklearn.pipeline import Pipeline
from src.codebase.utils.feature_selection import permutation_selector
from sklearn.preprocessing import StandardScaler
from scipy.stats import loguniform
from src.codebase.utils.hyper_tuning import randomized_search_CV
from sklearn.exceptions import ConvergenceWarning

# Set up a distribution, using pipeline-friendly naming conventions (mlp__)
param_dist = {
    "mlp__hidden_layer_sizes": [(8,),        # 8^1
                           (16,),       # 8^2
                           (32,),       # 8^3
                           (64,),       # 8^4
                           (128,),      # 8^5
                           (256,),      # 8^6
                           (512,)       # 8^7
                           ],             
    "mlp__alpha": loguniform(1e-5, 1e-1),
    "mlp__batch_size": ["auto"],
    "mlp__learning_rate_init": loguniform(5e-4, 1e-1),
    "mlp__shuffle": [False],
    "mlp__random_state": [42],
}

def mlp_runner(X_train, X_test, y_train):
    # Hides runtime-warnings from sklearn's extmath module
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    #   # Ceates a MLP model
    #   model = MLP(random_state=42)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),   # pipeline learns scaling params when .fit is called
        ("mlp", MLP(random_state=42))   # pipeline receives scaled data, trians the MLP
    ])

    #   # Get a scaler, that normalizes the X-values
    #   scaler = StandardScaler()
    #   scaler.set_output(transform="pandas")       # sets the output to being a pandas datafram instead of numpy array
    #   X_train_s = scaler.fit_transform(X_train)   # fit on train only
    #   X_test_s = scaler.transform(X_test)         # reuse train statistics
    

    # Spørgsmål til feature selection: 
    # 1. Hvorfor træner vi modellen i feature selection, dette giver højst sandsyneligt data leakage. 
    # 2. Nu benytter feature selection sig ikke a skalerede værdier for x_train og x_test. Er dette et problem? Har i skrevet det nogle stedet i rapporten?
    # 3. Sidste ting. Har ændret at scoring er MSE inden i permutation selector funktionen

    # Feature selection
    x_selected_train, x_selected_test = permutation_selector(pipeline, X_train, X_test, y_train)

    #grid = gridSearch_CV(model, param_grid, X_train_s, y_train)
    grid = randomized_search_CV(pipeline, param_dist, 12, x_selected_train, y_train)

    return grid, x_selected_test


    # OLD CODE:

    # Hides runtime-warnings from sklearn's extmath module
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # MAKE A PIPELINE IN MLP HERE

    # Ceates a MLP model
    model = MLP(random_state=42)

    # Get a scaler, that normalizes the X-values
    scaler = StandardScaler()
    scaler.set_output(transform="pandas")       # sets the output to being a pandas datafram instead of numpy array
    X_train_s = scaler.fit_transform(X_train)   # fit on train only
    X_test_s = scaler.transform(X_test)         # reuse train statistics

    # Feature selection
    x_selected_train, x_selected_test = permutation_selector(model, X_train_s, X_test_s, y_train)

    #grid = gridSearch_CV(model, param_grid, X_train_s, y_train)
    grid = randomized_search_CV(model, param_dist, 12, x_selected_train, y_train)

    return grid, x_selected_test
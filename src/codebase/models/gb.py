import warnings
from sklearn.ensemble import GradientBoostingRegressor as GBR
from sklearn.preprocessing import StandardScaler
from scipy.stats import loguniform
from src.codebase.utils.hyperTuning import randomizedSearch_CV


param_dist = {
    "loss": ["squared_error"],
    "learning_rate": [0.05, 0.1, 0.15],
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 5, 7],
    "min_samples_split": [2, 5, 10, 30],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_leaf_nodes": [None, 10, 20, 30],
    "random_state": [43]
}

def gb_runner(X_train, X_test, y_train):
    # Hides runtime-warnings from sklearn's extmath module
    warnings.filterwarnings("ignore", category=RuntimeWarning, module="sklearn.utils.extmath")

    # Creates a GBR model
    model = GBR()

    # Get a scaler, that normalizes the X-values
    #scaler = StandardScaler()
    X_train_s = model.fit_transform(X_train)   # fit on train only
    X_test_s = model.transform(X_test)         # reuse train statistics

    # Make feature selection here
    grid = randomizedSearch_CV(model, param_dist, 24, X_train_s, y_train)
    print("Best score: ", grid.best_score_)

    return grid, X_test_s
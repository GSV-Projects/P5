import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from scipy.stats import randint
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Folds amount is n_splits + 1 in time series split!

# 21905 antallet af samples der bruges til træning (70% af datasæt pr. node)
# 32 splits, 33 folds for time series splits

tscv = TimeSeriesSplit(
    n_splits=31, # svarer til en fold size på 7.13 dage worth af samples. Der er 32 folds.
    test_size=(96*7) - 1
)

def randomizedSearch_CV(model, params, set_candidates, X, y):
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_jobs=15,
        cv=tscv,
        verbose=1,
        random_state=42,
        n_iter=set_candidates
    )
    return random_search.fit(X, y)

# - - Example - -

# GridSearch parameter options grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10], 
    'bootstrap': [True, False]
    }

# RandomSearch distrubutinos to randomly sample from
param_dist = {
    'n_estimators': randint(50, 200),
    'max_depth': [None, 5, 10],
    'min_samples_split': randint(2, 10),
    'bootstrap': [True, False]
    }

def main():
    X, y = make_classification(n_samples=200,n_features=10, n_classes=2,random_state=42)
    model = RandomForestClassifier(random_state=42)
    
    grid = gridSearch_CV(model, param_grid, X, y)
    print("Grid Search Best Params:")
    print(grid.best_params_)
    print("Score:", grid.best_score_)

    rand = randomizedSearch_CV(model, param_dist, X, y)
    print("\nRandomized Search Best Params:")
    print(rand.best_params_)
    print("Score:", rand.best_score_)

#main()
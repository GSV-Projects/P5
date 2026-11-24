import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from scipy.stats import randint

def gridSearch_CV(model, params, X, y):
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=params,
        cv=5,
        n_jobs=15,
        verbose=1
    )
    return grid_search.fit(X, y)

def randomizedSearch_CV(model, params, X, y):
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=10,
        cv=5,
        random_state=42,
        n_jobs=15,
        verbose=1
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
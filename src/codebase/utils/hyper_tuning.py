from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# There are a total of 28182 samples. 90% of which is training samples: 25363,8. 10% of which is testing data: 2.818,2
# max_train_split will be set to default as not setting an expanding window results in the best results for both the CV training validation but also the testing results
# test_size will also be set to default as we are trying to predict a month worth of samples in the testing phase (10% of the dataset) and we want to mimic this in the training.
    # Therefore, we are using n_splits = 8 as since this denotes training on a month and then predicting on the following month.
tscv = TimeSeriesSplit(
    n_splits=8,
)

def randomized_search_CV(model, params, set_candidates, training_data, training_targets):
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
    random_search = RandomizedSearchCV(
        estimator=model,
        param_distributions=params,
        n_iter=set_candidates,
        n_jobs=15,
        cv=tscv,
        verbose=0,
        random_state=42,
        scoring = {
        "mse": "neg_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
        },
        refit="mse",
        return_train_score=True,
    )
    return random_search.fit(training_data, training_targets)
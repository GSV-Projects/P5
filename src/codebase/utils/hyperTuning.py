from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Folds amount is n_splits + 1 in time series split!

# 21905 antallet af samples der bruges til træning (70% af datasæt pr. node)
# 32 splits, 33 folds for time series splits

tscv = TimeSeriesSplit(
    n_splits=31, # svarer til en fold size på 14.26 dage worth af samples. Der er 16 folds.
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
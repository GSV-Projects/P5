import pytest
import numpy as np
import pandas as pd

@pytest.fixture
def sample_data():

    x_train = pd.DataFrame({
        "feature_1": [10, 12, 15, 18, 20, 22],
        "feature_2": [3, 4, 5, 6, 7, 8],
    })

    x_test = pd.DataFrame({
        "feature_1": [14, 17, 19],
        "feature_2": [4, 5, 6]
    })

    y_train = np.array([100, 120, 150, 180, 200, 220])

    return x_train, x_test, y_train

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def feature_data():
    x_train = pd.DataFrame({
        "weekday_sin": np.arange(20),
        "weekday_cos": np.arange(20) + 1,
        "hour_sin": np.arange(20) + 2,
        "hour_cos": np.arange(20) + 3,
        "feature_1": np.arange(20) + 4,
        "feature_2": np.arange(20) + 5
    })

    x_test = pd.DataFrame({
        "weekday_sin": np.arange(5),
        "weekday_cos": np.arange(5) + 1,
        "hour_sin": np.arange(5) + 2,
        "hour_cos": np.arange(5) + 3,
        "feature_1": np.arange(5) + 4,
        "feature_2": np.arange(5) + 5
    })

    y_train = np.arange(20)

    return x_train, x_test, y_train
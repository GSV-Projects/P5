import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from src.codebase.utils.feature_selection import permutation_selector
from src.codebase.utils.feature_selection import mutual
from src.codebase.utils.feature_selection import RFE_selector
from src.codebase.utils.feature_selection import RFECV_selector


# Ignore warnings about the deprecation of the inplace Dataframe keyword drop()
pytestmark = pytest.mark.filterwarnings(
    "ignore:The inplace keyword in DataFrame.drop is deprecated:Warning"
)


def test_mutual_removes_features_below_threshold(feature_data):
    '''
    Test for mutual information, to see if features under a threshold gets removed
    '''
    # Unpack the sample_data fixture.
    x_train, x_test, y_train = feature_data

    # Create copies because mutual() modifies the input DataFrames.
    x_train = x_train.copy()
    x_test = x_test.copy()

    # Define mutual information scores for each feature.
    # Column order:
    # weekday_sin, weekday_cos, hour_sin, hour_cos, feature_1, feature_2
    mock_scores = np.array([0.01, 0.2, 0.01, 0.01, 0.2, 0.01])

    # Use patch to replace the scikit function with a mock function and set the return value to the mock importance scores.
    with patch(
        "src.codebase.utils.feature_selection.mutual_info_regression",
        return_value=mock_scores
    ) as mock_mutual:

        # Define return values for the function.
        selected_train, selected_test = mutual(
            x_train, x_test, y_train, threshold=0.05
        )

        # Assert that mutual information is calculated once.
        mock_mutual.assert_called_once()

        # Assert that the selected columns are correct.
        expected_columns = [
            "weekday_sin",
            "weekday_cos",
            "feature_1"
        ]

        assert list(selected_train.columns) == expected_columns
        assert list(selected_test.columns) == expected_columns

        # Assert that the training and test data have the same columns.
        assert list(selected_train.columns) == list(selected_test.columns)


def test_permutation_selector_selects_important_features(feature_data):
    '''
    Test for permutation importance, to see if features under a threshold gets removed
    '''
    # Unpack the sample_data fixture.
    x_train, x_test, y_train = feature_data

    # Create a mock model.
    mock_model = MagicMock()

    # Define which features should be selected.
    # Column order:
    # weekday_sin, weekday_cos, hour_sin, hour_cos, feature_1, feature_2
    mock_importance = np.array([0.1, -0.1, -0.1, 0.2, -0.1, 0.3])
    
    # Mocks the result from permutation importance
    fake_importance = MagicMock()
    fake_importance.importances_mean = mock_importance

    # Use patch to replace the scikit functions with mock functions and set the return value to the mock importance scores.
    with patch(
        "src.codebase.utils.feature_selection.train_test_split",
        return_value=(
            x_train.iloc[:18],
            x_train.iloc[18:],
            y_train[:18],
            y_train[18:]
        )
    ) as mock_split, patch(
        "src.codebase.utils.feature_selection.permutation_importance",
        return_value=fake_importance
    ) as mock_importance_function:
        selected_train, selected_test = permutation_selector(
            mock_model, x_train, x_test, y_train
        )

        # Assert that the data is split once.
        mock_split.assert_called_once()

        # Assert that the model is fitted once.
        mock_model.fit.assert_called_once()

        # Assert that permutation importance is calculated once.
        mock_importance_function.assert_called_once()

        # Assert that the selected features are correct.
        # weekday_sin is selected, so weekday_cos is also selected.
        # feature_2 is selected because its importance is above zero.
        expected_columns = [
            "weekday_sin",
            "weekday_cos",
            "hour_sin", 
            "hour_cos",
            "feature_2"
        ]

        assert list(selected_train.columns) == expected_columns
        assert list(selected_test.columns) == expected_columns

        # Assert that the selected data contains the correct number of rows.
        assert len(selected_train) == len(x_train)
        assert len(selected_test) == len(x_test)


def test_RFE_selector_returns_selected_features(feature_data):
    '''
    Test for RFE, to see if features under a threshold gets removed
    '''
    # Unpack the sample_data fixture.
    x_train, x_test, y_train = feature_data

    # Define which features RFE should select.
    mock_support = np.array([True, False, True, False, True, False])

    # Use patch to replace the scikit function with a mock function
    with patch(
        "src.codebase.utils.feature_selection.RFE"
    ) as mock_rfe:

        # Define the mock selector.
        mock_selector = mock_rfe.return_value
        mock_selector.support_ = mock_support

        # Run the RFE selector.
        selected_train, selected_test = RFE_selector(
            MagicMock(), x_train, x_test, y_train
        )

        # Assert that the selector is fitted once.
        mock_selector.fit.assert_called_once_with(x_train, y_train)

        # Assert that the correct features are selected.
        expected_columns = [
            "weekday_sin",
            "hour_sin",
            "feature_1"
        ]

        assert list(selected_train.columns) == expected_columns
        assert list(selected_test.columns) == expected_columns

        # Assert that the correct number of features is selected.
        assert selected_train.shape[1] == 3
        assert selected_test.shape[1] == 3


def test_RFECV_selector_returns_selected_features(feature_data):
    '''
    Test for RFECV, to see if features under a threshold gets removed
    '''
    x_train, x_test, y_train = feature_data

    # Define which features RFECV should select.
    mock_support = np.array([False, True, True, False, False, True])

    with patch(
        "src.codebase.utils.feature_selection.RFECV"
    ) as mock_rfecv:

        # Define the mock selector.
        mock_selector = mock_rfecv.return_value
        mock_selector.support_ = mock_support

        # Run the RFECV selector.
        selected_train, selected_test = RFECV_selector(
            MagicMock(), x_train, x_test, y_train
        )

        # Assert that the selector is fitted once.
        mock_selector.fit.assert_called_once_with(x_train, y_train)

        # Assert that the correct features are selected.
        expected_columns = [
            "weekday_cos",
            "hour_sin",
            "feature_2"
        ]

        assert list(selected_train.columns) == expected_columns
        assert list(selected_test.columns) == expected_columns

        # Assert that the correct number of features is selected.
        assert selected_train.shape[1] == 3
        assert selected_test.shape[1] == 3
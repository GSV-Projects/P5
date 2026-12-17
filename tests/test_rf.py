import pandas as pd
import numpy as np
from unittest.mock import patch
from src.codebase.models.rf import rf_runner



def test_rf_runner_returns_model_and_test_data(sample_data):
    '''
    Tests whether the rf_runner function returns the fitted model and the selected test data correctly.

    Args:
        sample_data (tuple): Dataframes from the fixture defined in conftest.py.
    
    '''

    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Create mock-models for the permutation_selector and randomized_search_CV functions.
    mock_model = "fitted_model"
    mock_selected_test = x_test[["feature_1", "feature_2"]]

    # Use patch to replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.rf.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.rf.randomized_search_CV"
    ) as mock_search:

        # Define return values for the mock functions.
        mock_selector.return_value = (
            x_train[["feature_1", "feature_2"]],
            mock_selected_test
        )   
        mock_search.return_value = mock_model

        # Call the rf_runner function with the sample data.   
        model, selected_test = rf_runner(
            x_train, x_test, y_train
        )   

        # Assert that the returned model and selected test data match the expected mock values.
        assert model == mock_model
        assert selected_test.equals(mock_selected_test)


def test_rf_runner_calls_feature_selection(sample_data):
    '''
    Tests whether the rf_runner calls the feature selection function correctly.

    Args:
        sample_data (tuple): Dataframes from the fixture defined in conftest.py.
    
    '''
    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Use patch to replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.rf.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.rf.randomized_search_CV"
    ) as mock_search:

        # Define return value for permutation_selector.
        mock_selector.return_value = (x_train, x_test)

        # Run the runner for random forest.
        rf_runner(x_train, x_test, y_train)

        # Assert if the feature selection function is called once.
        mock_selector.assert_called_once()

        # Get the arguments used in the feature selection function.
        args = mock_selector.call_args[0]

        # Assert if the arguments are the same as the input for the runner.
        assert args[1] is x_train
        assert args[2] is x_test
        assert args[3] is y_train


def test_rf_runner_calls_hyperparameter_tuning(sample_data):
    '''
    Tests whether the rf_runner calls the hyperparameter_tuning function correctly.

    Args:
        sample_data (tuple): Dataframes from the fixture defined in conftest.py.
    
    '''
    x_train, x_test, y_train = sample_data

    # Use patch to replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.rf.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.rf.randomized_search_CV"
    ) as mock_search:

        # Define return value for permutation_selector.
        mock_selector.return_value = (x_train, x_test)

        # Run the runner for random forest
        rf_runner(x_train, x_test, y_train)

        # Assert if the hyperparameter tuning function is only called once.
        mock_search.assert_called_once()

        # Get the arguments used in the hyperparameter tuning function.
        args = mock_search.call_args[0]

        # Assert if the arguments are as expected
        assert args[1] is not None  # Parameter distribution
        assert args[2] == 20        # Number of iterations
        assert args[3] is x_train   # Selected training data in this mock setup
        assert args[4] is y_train   # Target values
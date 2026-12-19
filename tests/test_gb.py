
from unittest.mock import patch
from src.codebase.models.gb import gb_runner


def test_gb_runner_returns_model_and_test_data(sample_data):
    '''
    Tests whether the gb_runner function returns the fitted model and the selected test data correctly.

    Args:
        sample_data (tuple): Contains the training data, test data and target values from conftest.py.
    '''

    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Create mock-model and expected selected test data.
    mock_model = "fitted_model"
    mock_selected_test = x_test[["feature_1", "feature_2"]]

    # Replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.gb.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.gb.randomized_search_CV"
    ) as mock_search:

        # Define return values for the mock functions.
        mock_selector.return_value = (
            x_train[["feature_1", "feature_2"]],
            mock_selected_test
        )
        mock_search.return_value = mock_model

        # Call the gb_runner function with the sample data.
        model, selected_test = gb_runner(
            x_train, x_test, y_train
        )

        # Assert that the returned model and selected test data match the expected values.
        assert model == mock_model
        assert selected_test.equals(mock_selected_test)


def test_gb_runner_calls_feature_selection(sample_data):
    '''
    Tests whether the gb_runner calls the feature selection function correctly.

    Args:
        sample_data (tuple): Contains the training data, test data and target values from conftest.py.
    '''

    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.gb.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.gb.randomized_search_CV"
    ) as mock_search:

        # Define return value for permutation_selector.
        mock_selector.return_value = (x_train, x_test)

        # Run the Gradient Boosting runner.
        gb_runner(x_train, x_test, y_train)

        # Assert that feature selection is called exactly once.
        mock_selector.assert_called_once()

        # Get the arguments used in the feature selection function.
        args = mock_selector.call_args[0]

        # Assert that the correct input data is passed to feature selection.
        assert args[1] is x_train
        assert args[2] is x_test
        assert args[3] is y_train


def test_gb_runner_calls_hyperparameter_tuning(sample_data):
    '''
    Tests whether the gb_runner calls the hyperparameter tuning function correctly.

    Args:
        sample_data (tuple): Contains the training data, test data and target values from conftest.py.
    '''

    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.gb.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.gb.randomized_search_CV"
    ) as mock_search:

        # Define return value for permutation_selector.
        mock_selector.return_value = (x_train, x_test)

        # Run the Gradient Boosting runner.
        gb_runner(x_train, x_test, y_train)

        # Assert that hyperparameter tuning is called exactly once.
        mock_search.assert_called_once()

        # Get the arguments used in the hyperparameter tuning function.
        args = mock_search.call_args[0]

        # Assert that the arguments are as expected.
        assert args[1] is not None   # Parameter distribution
        assert args[2] == 30         # Number of iterations
        assert args[3] is x_train    # Selected training data in this mock setup
        assert args[4] is y_train    # Target values

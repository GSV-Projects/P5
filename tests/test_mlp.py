
from unittest.mock import patch
from src.codebase.models.mlp import mlp_runner
from sklearn.preprocessing import StandardScaler


def test_mlp_runner_returns_model_and_test_data(sample_data):
    '''
    Tests whether the mlp_runner function returns the fitted model and the selected test data correctly.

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
        "src.codebase.models.mlp.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.mlp.randomized_search_CV"
    ) as mock_search:

        # Define return values for the mock functions.
        mock_selector.return_value = (
            x_train[["feature_1", "feature_2"]],
            mock_selected_test
        )
        mock_search.return_value = mock_model

        # Call the mlp_runner function with the sample data.
        model, selected_test = mlp_runner(
            x_train, x_test, y_train
        )

        # Assert that the returned model and selected test data match the expected values.
        assert model == mock_model
        assert selected_test.equals(mock_selected_test)


def test_mlp_runner_calls_feature_selection(sample_data):
    '''
    Tests whether the mlp_runner calls the feature selection function correctly.

    Args:
        sample_data (tuple): Contains the training data, test data and target values from conftest.py.
    '''

    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.mlp.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.mlp.randomized_search_CV"
    ) as mock_search:

        mock_selector.return_value = (x_train, x_test)
        # tests/test_mlp.py::test_mlp_runner_calls_feature_selection - assert    feature_1  feature_2\n0  -1.447922   -1.46385\n1  -0.978326   -0.87831\n2  -0.273931   -0.29277\n3   0.430463    0.29277\n4   0.900060    0.87831\n5   1.369656    1.46385 is    feature_1...
        # Run the MLP runner.
        mlp_runner(x_train, x_test, y_train)

        scaler = StandardScaler()                   # Scales the training and test data as done in the mlp runner
        scaler.set_output(transform="pandas")       # sets the output to being a pandas datafram instead of numpy array
        x_train_s = scaler.fit_transform(x_train)   # fit on train only
        x_test_s = scaler.transform(x_test)         # reuse train statistics

        # Assert that feature selection is called exactly once.
        mock_selector.assert_called_once()

        # Get the arguments used in the feature selection function.
        args = mock_selector.call_args[0]
        print("here are the arguments:", args)

        # Assert that the correct input data is passed to feature selection.
        # Use equals() as we are comparing pandas dataframes and not just checking if they are the same object in memory.
        assert args[1].equals(x_train_s)
        assert args[2].equals(x_test_s)
        assert args[3] is y_train


def test_mlp_runner_calls_hyperparameter_tuning(sample_data):
    '''
    Tests whether the mlp_runner calls the hyperparameter tuning function correctly.

    Args:
        sample_data (tuple): Contains the training data, test data and target values from conftest.py.
    '''

    # Unpack the sample_data fixture.
    x_train, x_test, y_train = sample_data

    # Replace permutation_selector and randomized_search_CV with mock functions.
    with patch(
        "src.codebase.models.mlp.permutation_selector"
    ) as mock_selector, patch(
        "src.codebase.models.mlp.randomized_search_CV"
    ) as mock_search:

        # Define return value for permutation_selector.
        selected_train = x_train[["feature_1", "feature_2"]]
        selected_test = x_test[["feature_1", "feature_2"]]

        mock_selector.return_value = (selected_train, selected_test)

        # Run the MLP runner.
        mlp_runner(x_train, x_test, y_train)

        # Assert that hyperparameter tuning is called exactly once.
        mock_search.assert_called_once()

        # Get the arguments used in the hyperparameter tuning function.
        args = mock_search.call_args[0]

        # Assert that the arguments are as expected.
        assert args[1] is not None  # Parameter distribution
        assert args[2] == 12         # Number of iterations
        assert args[3] is selected_train
        assert args[4] is y_train

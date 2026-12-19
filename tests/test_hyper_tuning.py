from unittest.mock import MagicMock, patch
from src.codebase.utils.hyper_tuning import randomized_search_CV

def test_randomized_search_CV():
    '''
    Test to see if RandomizedSearchCV is called with the right setup, calls fit on the data and returns a fitted estimator.
    '''
    
    # Create dummy inputs for the function
    model = MagicMock()
    params = {"n_estimators": [100, 200]}
    training_data = MagicMock()
    training_targets = MagicMock()
    set_candidates = 20

    # Create a mock RandomizedSearchCV object
    mock_search = MagicMock()
    mock_search.fit.return_value = mock_search

    # Replace RandomizedSearchCV with a mock and call the function
    with patch(
        "src.codebase.utils.hyper_tuning.RandomizedSearchCV",
        return_value=mock_search
    ) as mock_random_search:

        result = randomized_search_CV(
            model, params, set_candidates, training_data, training_targets
        )

    # Check that RandomizedSearchCV was initialized correctly
    mock_random_search.assert_called_once_with(
        estimator=model,
        param_distributions=params,
        n_iter=20,
        n_jobs=15,
        cv=mock_random_search.call_args.kwargs["cv"],
        verbose=0,
        random_state=42,
        scoring={
            "mse": "neg_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2"
        },
        refit="mse",
        return_train_score=True
    )

    # Check that fit was called with the correct data
    mock_search.fit.assert_called_once_with(training_data, training_targets)

    # Check that the fitted model is returned
    assert result is mock_search
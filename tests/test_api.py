
import numpy as np
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
from src.codebase.utils.api import request_api_meteo
from src.codebase.utils.api import api_client_openmeteo
import pandas as pd
from unittest.mock import patch, MagicMock



def test_api_client_openmeteo_returns_first_response():
    '''
    Test to see if the function api_client_openmeteo returns what is expected

    '''

    # Create a mock API response.
    mock_response = MagicMock()

    # Replace the openmeteo functions with mock functions.
    with patch(
        "src.codebase.utils.api.requests_cache.CachedSession"
    ) as mock_session, patch(
        "src.codebase.utils.api.retry"
    ) as mock_retry, patch(
        "src.codebase.utils.api.openmeteo_requests.Client"
    ) as mock_client:

        # Define return values for the mocked functions.
        mock_session.return_value = "cached_session"
        mock_retry.return_value = "retry_session"

        mock_api = MagicMock() # Create a mock object for the results from the api
        mock_client.return_value = mock_api # Mocks the response from openmetoe

        mock_api.weather_api.return_value = [mock_response] # Mocks the weather api results

        # Call the function.
        response = api_client_openmeteo()

        # Assert that the first API response is returned.
        assert response is mock_response

        # Assert that the API client is called once.
        mock_client.assert_called_once()

        # Assert that the API is called once.
        mock_api.weather_api.assert_called_once()

        # Assert that the API receives the expected URL.
        args, kwargs = mock_api.weather_api.call_args
        assert args[0] == "https://historical-forecast-api.open-meteo.com/v1/forecast"

        # Assert that the requested parameters are passed.
        assert kwargs["params"]["latitude"] == 48.699287
        assert kwargs["params"]["longitude"] == 12.651101
        assert kwargs["params"]["timezone"] == "Europe/Berlin"



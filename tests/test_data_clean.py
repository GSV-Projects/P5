from unittest.mock import patch, MagicMock
import pandas as pd
import numpy as np

# Create dummy dataframes for the import
dummy_df = pd.DataFrame({
    "timestamp": pd.date_range(
        start="2025-01-01",
        periods=675,
        freq="15min"
    ).tolist() * 12,
    "node": np.repeat(
        [25, 26, 27, 28, 29, 32, 34, 35, 36, 37, 43, 44],
        675
    ),
    "consumes": np.tile(np.arange(675) + 100, 12),
    "generated": np.tile(np.arange(675) + 10, 12)
})

dummy_dfAPI = pd.DataFrame({
    "duplicate_1": np.arange(674),
    "duplicate_2": np.arange(674),
    "temperature": np.arange(674),
    "wind": np.arange(674)
})

# Prevent the real CSV files from being read during import
with patch(
    "pandas.read_csv",
    side_effect=[dummy_df, dummy_dfAPI] # Creates the two dataframes when pandas.read_csv is called
):
    from src.codebase.utils.data_clean import (
        data_clean,
        read_csv,
        extract_and_clean
    )

def test_data_clean():
    '''
    Test to see if relevant functions are called, csv files are read and return type is as expected
    '''
    # Create dummy dataframes
    df = MagicMock()
    dfAPI = MagicMock()
    cleaned_data = [pd.DataFrame({"feature": [1, 2, 3]})]

    # Mock the CSV reading and cleaning functions
    with patch(
        "src.codebase.utils.data_clean.read_csv",
        side_effect=[df, dfAPI]
    ) as mock_read, patch(
        "src.codebase.utils.data_clean.extract_and_clean",
        return_value=cleaned_data
    ) as mock_clean:

        result = data_clean()

    # Check that both CSV files are read
    assert mock_read.call_count == 2

    # Check that the correct file paths are used
    mock_read.assert_any_call("src/data/PowerMeasurement2025.csv")
    mock_read.assert_any_call("src/data/api_data.csv")

    # Check that extract_and_clean is called with both dataframes
    mock_clean.assert_called_once_with(df, dfAPI)

    # Check that the cleaned data is returned
    assert result is cleaned_data



def test_extract_and_clean():
    '''
    Test to see if the correct data is extracted and cleaned from the two given dataframes.
    '''
    # Create dummy data for all nodes
    # 675 entries of time data
    timestamps = pd.date_range(
        start="2025-01-01",
        periods=675,
        freq="15min"
    )

    # Create a dataframe for each node and add consumed and generated columns
    df = pd.DataFrame({
        "timestamp": list(timestamps) * 11,
        "node": np.repeat(
            [25, 26, 27, 28, 29, 32, 34, 35, 36, 37, 43],
            675
        ),
        "consumed": np.tile(np.arange(675) + 100, 11),
        "generated": np.tile(np.arange(675) + 10, 11)
    })

    # Create dataframe to simulate the dataframe from the API data
    # dublicate_1 and dublicate_2 are columns to be removed
    dfAPI = pd.DataFrame({
        "duplicate_1": np.arange(674),
        "duplicate_2": np.arange(674),
        "temperature": np.arange(674),
        "wind": np.arange(674)
    })

    # Call the cleaning function
    result = extract_and_clean(df, dfAPI)

    # Check that one dataframe is returned for each node
    assert len(result) == 12

    # Check that the expected columns exist
    expected_columns = [
        "time",
        "hour_sin",
        "hour_cos",
        "weekday_sin",
        "weekday_cos",
        "month",
        "laggedDay",
        "laggedWeek",
        "holiday",
        "temperature",
        "wind",
        "Active_power"
    ]

    # Check for every dataframe
    for node_df in result:
        # Check that the expected columns are present
        assert list(node_df.columns) == expected_columns

        # Check that there are no missing values
        assert not node_df.isna().any().any()

        # Check that lagged week values are present
        assert node_df["laggedWeek"].notna().all()

        # Check that active power is calculated correctly (100-10)
        assert (node_df["Active_power"] == 90).all()
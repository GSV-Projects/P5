import pandas as pd
import numpy as np
import holidays

# Global variables
nodes = [25,26,27,28,29,32,34,35,36,37,43,44] # Given Nodes in dataset

def data_clean():
    '''
    Function to be called in main for data cleaning
    
    Returns:
        list: list of Dataframes for all nodes, with features and active power.
    '''
    List_of_DF = [] 
    df = read_csv("src/data/PowerMeasurement2025.csv") # Read data from GridData csv
    dfAPI = read_csv("src/data/api_data.csv") # Read data from API csv
    List_of_DF = extract_and_clean(df, dfAPI) # Extract and clean the features and put in datafram
    
    return List_of_DF

def read_csv(path):
    '''
    Function for reading path for CSV files

    Args: 
        path (String): path to the csv

    Returns:
        df: Dataframe of the csv file
    '''
    return pd.read_csv(path, sep=None, engine="python")

def extract_and_clean(df, dfAPI):
    '''
    Function for filtering columns.
    Extracting time, weekday, lagged values and holidays.
    Creating dataFrame and concatenation with API dataframe. 

    Args:
        df (df): First dataframe.
        dfAPI (df): Second dataframe.

    Returns:
        list: list of dataframes.
    '''

    dfAPI = dfAPI.drop(dfAPI.columns[[0, 1]], axis=1)  # Drop column 0 and 1 from API csv as they are duplicate
    
    df = df[df.iloc[:,1] != 41] # Filter out node 41

    frames =[]
    NAindex = []
    timestamps = []   # NEW: one timestamp series per node

    # Create a new dataframe for each node
    for node in nodes:
        d = df[df.iloc[:,1] == node] # Node number
        d = d.iloc[:-1] # Remove last row so it aligns with API data

        y = d.iloc[:, 2] - d.iloc[:, 3] # Active power = consumes_kW - generated_kW

        # Conversion of hours with cyclical time encoding
        Time = pd.to_datetime(d.iloc[:, 0])
        hour_sin = np.sin(2* np.pi *(Time.dt.hour + Time.dt.minute / 60) / 24)
        hour_cos = np.cos(2* np.pi * (Time.dt.hour + Time.dt.minute / 60) / 24)

        # Conversion of weekday with cyclical time encoding
        weekday_sin = np.sin(2* np.pi *(Time.dt.day_of_week) / 7)
        weekday_cos = np.cos(2* np.pi * (Time.dt.day_of_week) / 7)

        # Month
        month = Time.dt.month

        # Lagged values
        laggedDay = y.shift(96) # 24 (hours) * 4 (intervals of 15 min)
        laggedWeek = y.shift(672) # 24 (hours) * 4 (intervals of 15 min) * 7 (days in a week)


        # Collecting german holidays with specified subdiv as the state 'bayern' and year '2025'.
        de_holidays = holidays.country_holidays('DE', subdiv='BY', years=2025)
        holiday = Time.dt.date.isin(sorted(de_holidays.keys())).astype(int)

        # Create dataframe with specified columns as follows: 
        X = pd.DataFrame({
            "time": Time.dt.hour + Time.dt.minute / 60,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "weekday_sin": weekday_sin,
            "weekday_cos": weekday_cos,
            "month": month,
            "laggedDay": laggedDay,
            "laggedWeek": laggedWeek,
            "holiday": holiday
        }, index=Time.index)

        # Concatinates the created dataframe with the API dataframe and then concatinates active power as a column in the end
        new_df = pd.concat([X.reset_index(drop=True), dfAPI.reset_index(drop=True), pd.DataFrame({"Active_power": y}).reset_index(drop=True)],axis=1)
        # Find rows containing NA values in this node
        NAindex.extend(new_df.index[new_df.isna().any(axis=1)].tolist())

        frames.append(new_df)
        timestamps.append(Time.reset_index(drop=True))   # NEW

# Drop rows containing NA values from EVERY node
    for i in range(len(frames)):
        frames[i] = frames[i].drop(index=NAindex).reset_index(drop=True)
        # NEW: put the matching timestamps back as the index, after the drop
        ts = timestamps[i].drop(index=NAindex).reset_index(drop=True)
        frames[i].index = pd.DatetimeIndex(ts)
    return frames


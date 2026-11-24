import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

def api_client_openmeteo():
    '''
    Function to be called for setting up the Open-Meteo API client and returning list of weather API objects.
    
    Returns:
        list: list of weather api objects for each location specified in the parameters of the api call. This definition only includes one location, hence the return being responses[0]
    '''

    # Setup the Open-Meteo API client with cache and retry on error
    cache_session = requests_cache.CachedSession('.cache', expire_after = 3600)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)

    # Make sure all required weather variables are listed here
    # The order of variables in hourly or daily is important to assign them correctly below
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    params = {
        "latitude": 48.699287,
        "longitude": 12.651101,
        "start_date": "2025-01-01",
        "end_date": "2025-11-22",
        "minutely_15": ["precipitation", "temperature_2m", "wind_gusts_10m", "wind_speed_10m", "global_tilted_irradiance_instant", "snowfall", "wind_speed_80m", "relative_humidity_2m", "dew_point_2m", "wind_direction_10m", "wind_direction_80m", "sunshine_duration", "apparent_temperature", "snowfall_height", "is_day", "shortwave_radiation_instant"],
        "timezone": "Europe/Berlin",
    }
    responses = openmeteo.weather_api(url, params = params)
    # Process first location. Add a for-loop for multiple locations or weather models
    return responses[0]

def request_api_meteo():
    '''
    Function to be called for cleaning and creation of the Pandas dataframe object, and csv file, containing weather data and timestamps within the specified timezone of the requested location. 
    
    This function calls `api_client_openmeteo()`, which sets up the API client with Open-Meteo.
    '''

    # Gather response from API client Open-Meteo
    response = api_client_openmeteo()

    # Stdout for verification on location
    print(f"Coordinates: {abs(response.Latitude())}°{'S' if response.Latitude() < 0 else 'N'} {abs(response.Longitude())}°{'W' if response.Longitude() < 0 else 'E'}")
    print(f"Elevation: {response.Elevation()} m asl")
    print(f"Timezone: {response.Timezone()}{response.TimezoneAbbreviation()}")
    print(f"Timezone difference to GMT+0: {response.UtcOffsetSeconds()}s")

    # Process minutely_15 data. The order of variables needs to be the same as requested.
    minutely_15 = response.Minutely15()
    minutely_15_precipitation = minutely_15.Variables(0).ValuesAsNumpy()
    minutely_15_temperature_2m = minutely_15.Variables(1).ValuesAsNumpy()
    minutely_15_wind_gusts_10m = minutely_15.Variables(2).ValuesAsNumpy()
    minutely_15_wind_speed_10m = minutely_15.Variables(3).ValuesAsNumpy()
    minutely_15_global_tilted_irradiance_instant = minutely_15.Variables(4).ValuesAsNumpy()
    minutely_15_snowfall = minutely_15.Variables(5).ValuesAsNumpy()
    minutely_15_wind_speed_80m = minutely_15.Variables(6).ValuesAsNumpy()
    minutely_15_relative_humidity_2m = minutely_15.Variables(7).ValuesAsNumpy()
    minutely_15_dew_point_2m = minutely_15.Variables(8).ValuesAsNumpy()
    minutely_15_wind_direction_10m = minutely_15.Variables(9).ValuesAsNumpy()
    minutely_15_wind_direction_80m = minutely_15.Variables(10).ValuesAsNumpy()
    minutely_15_sunshine_duration = minutely_15.Variables(11).ValuesAsNumpy()
    minutely_15_apparent_temperature = minutely_15.Variables(12).ValuesAsNumpy()
    minutely_15_snowfall_height = minutely_15.Variables(13).ValuesAsNumpy()
    minutely_15_is_day = minutely_15.Variables(14).ValuesAsNumpy()
    minutely_15_shortwave_radiation_instant = minutely_15.Variables(15).ValuesAsNumpy()
    
    # Convert the API's Unix timestamps into a list of timezone-aware datetimes for the requested location
    minutely_15_data = {
        "date": pd.date_range(                                                      # Date_range function evenly distributes timestamps over the start and end time, based on the freq parameter
            start = pd.to_datetime(minutely_15.Time(), unit = "s", utc = True),     # Finds correct timestamp in UTC based on Unix timestamp for start time
            end =  pd.to_datetime(minutely_15.TimeEnd(), unit = "s", utc = True),   # Finds correct timestamp in UTC based on Unix timestamp for end time
            freq = pd.Timedelta(seconds = minutely_15.Interval()),                  # Step size between timestamps (900 s = 15 min), taken from the API
            inclusive = "left"                                                      # Include start, exclude end (end is just after the last data point)
        ).tz_convert(response.Timezone().decode())                                  # Convert from UTC to correct timezone
    }

    # Creates the weather columns for the pandas dataframe using the already defined dataframe with timestamps as seen above
    minutely_15_data["precipitation"] = minutely_15_precipitation
    minutely_15_data["temperature_2m"] = minutely_15_temperature_2m
    minutely_15_data["wind_gusts_10m"] = minutely_15_wind_gusts_10m
    minutely_15_data["wind_speed_10m"] = minutely_15_wind_speed_10m
    minutely_15_data["global_tilted_irradiance_instant"] = minutely_15_global_tilted_irradiance_instant
    minutely_15_data["snowfall"] = minutely_15_snowfall
    minutely_15_data["wind_speed_80m"] = minutely_15_wind_speed_80m
    minutely_15_data["relative_humidity_2m"] = minutely_15_relative_humidity_2m
    minutely_15_data["dew_point_2m"] = minutely_15_dew_point_2m
    minutely_15_data["wind_direction_10m"] = minutely_15_wind_direction_10m
    minutely_15_data["wind_direction_80m"] = minutely_15_wind_direction_80m
    minutely_15_data["sunshine_duration"] = minutely_15_sunshine_duration
    minutely_15_data["apparent_temperature"] = minutely_15_apparent_temperature
    minutely_15_data["snowfall_height"] = minutely_15_snowfall_height
    minutely_15_data["is_day"] = minutely_15_is_day
    minutely_15_data["shortwave_radiation_instant"] = minutely_15_shortwave_radiation_instant
    
    # Creates the dataframe that now contains all the required 15 minutely data
    minutely_15_dataframe = pd.DataFrame(data = minutely_15_data)
    print("\nMinutely15 data\n", minutely_15_dataframe)

    # Removes the very first row to match with our CSV data
    df = minutely_15_dataframe.iloc[1:].reset_index(drop=True)

    # REMEMBER: Remove the comment below if you need to update the data in the CSV file api_data.csv
    #df.to_csv("src/data/api_data.csv", index=True)

request_api_meteo()
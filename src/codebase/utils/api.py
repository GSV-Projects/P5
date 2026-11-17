import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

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
	"minutely_15": ["global_tilted_irradiance_instant", "precipitation", "snowfall", "wind_gusts_10m", "wind_speed_80m", "temperature_2m"],
	"timezone": "Europe/Berlin",
}
responses = openmeteo.weather_api(url, params = params)

# Process first location. Add a for-loop for multiple locations or weather models
response = responses[0]
print(f"Coordinates: {abs(response.Latitude())}°{'S' if response.Latitude() < 0 else 'N'} {abs(response.Longitude())}°{'W' if response.Longitude() < 0 else 'E'}")
print(f"Elevation: {response.Elevation()} m asl")
print(f"Timezone: {response.Timezone()}{response.TimezoneAbbreviation()}")
print(f"Timezone difference to GMT+0: {response.UtcOffsetSeconds()}s")

# Process minutely_15 data. The order of variables needs to be the same as requested.
minutely_15 = response.Minutely15()
minutely_15_global_tilted_irradiance_instant = minutely_15.Variables(0).ValuesAsNumpy()
minutely_15_precipitation = minutely_15.Variables(1).ValuesAsNumpy()
minutely_15_snowfall = minutely_15.Variables(2).ValuesAsNumpy()
minutely_15_wind_gusts_10m = minutely_15.Variables(3).ValuesAsNumpy()
minutely_15_wind_speed_80m = minutely_15.Variables(4).ValuesAsNumpy()
minutely_15_temperature_2m = minutely_15.Variables(5).ValuesAsNumpy()

minutely_15_data = {
	"date": pd.date_range(
		start = pd.to_datetime(minutely_15.Time(), unit = "s", utc = True),
		end =  pd.to_datetime(minutely_15.TimeEnd(), unit = "s", utc = True),
		freq = pd.Timedelta(seconds = minutely_15.Interval()),
		inclusive = "left"
	).tz_convert(response.Timezone().decode())
}

minutely_15_data["global_tilted_irradiance_instant"] = minutely_15_global_tilted_irradiance_instant
minutely_15_data["precipitation"] = minutely_15_precipitation
minutely_15_data["snowfall"] = minutely_15_snowfall
minutely_15_data["wind_gusts_10m"] = minutely_15_wind_gusts_10m
minutely_15_data["wind_speed_80m"] = minutely_15_wind_speed_80m
minutely_15_data["temperature_2m"] = minutely_15_temperature_2m

minutely_15_dataframe = pd.DataFrame(data = minutely_15_data)
print("\nMinutely15 data\n", minutely_15_dataframe)

# Removes the very first row to match with our CSV data
df = minutely_15_dataframe.iloc[1:].reset_index(drop=True)

# REMEMBER: Remove this comment below if you need to update the data in the CSV file api_data.csv
#df.to_csv("src/data/api_data.csv", index=True)
import pandas as pd
import numpy as np
from datetime import date
import matplotlib.pyplot as plt

import holidays


df = pd.read_csv("Data/PowerMeasurement2025.csv", sep=None, engine="python")

# Filter out node 41
df = df[df.iloc[:,1] != 41]

nodes = [25,26,27,28,29,32,34,35,36,37,43,44]
List_of_DF = []

for node in nodes:
    d = df[df.iloc[:,1] == node]
    d = d.iloc[:-1]

    y = d.iloc[:, 2] - d.iloc[:, 3]          # active power
    #filtered = df.dropna(subset=[df.columns[2], df.columns[3]])

    # Time and time related stuff
    Time = pd.to_datetime(d.iloc[:, 0])
    hour_sin = np.sin(2* np.pi *(Time.dt.hour + Time.dt.minute / 60) / 24)
    hour_cos = np.cos(2* np.pi * (Time.dt.hour + Time.dt.minute / 60) / 24)

    #weekday = Time.dt.weekday
    weekday_sin = np.sin(2* np.pi *(Time.dt.day_of_week) / 7)
    weekday_cos = np.cos(2* np.pi * (Time.dt.day_of_week) / 7)


    month = Time.dt.month

    # Lagged values
    laggedDay = y.shift(96) # 24 (hours) * 4 (intervals of 15 min)
    laggedWeek = y.shift(672) # 24 (hours) * 4 (intervals of 15 min) * 7 (days in a week)


    # Holidays
    de_holidays = holidays.country_holidays('DE', subdiv='BY', years=2025)
    holiday = Time.dt.date.isin(sorted(de_holidays.keys())).astype(int)





    X = pd.DataFrame({
        "time": Time.dt.hour + Time.dt.minute / 60,
        "hour_sin": hour_sin,
        "hour_cos": hour_cos,
        "weekday_sin": weekday_sin,
        "weekday_cos": weekday_cos,
        "month": month,
        "laggedDay": laggedDay,
        "laggedWeek": laggedWeek,
        "holiday": holiday,
        'Active_power': y
    }, index=Time.index)

    List_of_DF.append(X)




print(List_of_DF[11])





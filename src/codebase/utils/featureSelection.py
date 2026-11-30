import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold, SelectKBest, mutual_info_regression, r_regression, f_regression




def feature_select(df: pd.DataFrame, target: pd.DataFrame, threshold: int):
    df = variance_threshold(df)
    df = mutual(df, target, threshold)
    return df



def variance_threshold(df: pd.DataFrame):

    selector = VarianceThreshold(threshold=(.8 * (1 - .8)))

    selector.fit_transform(df)

    return df




def mutual(df: pd.DataFrame, target: pd.Series, threshold):

    feature_group = [["weekday_sin", 'weekday_cos'], ['hour_sin', 'hour_cos']]


    mi_scores = mutual_info_regression(
    df,
    target
    )

    mi_df = pd.DataFrame({
        'Feature': df.columns,
        'MI Score': mi_scores
    }).sort_values(
        by='MI Score',
        ascending=True
    )
    list = []

    for index, row in mi_df.iterrows():
        if row['MI Score'] < threshold:
            if row['Feature'] in feature_group[0] or row['Feature'] in feature_group[1]:
                list.append(row['Feature'])
            else:
                df.drop(columns=[row['Feature']], inplace=True)


    if set(feature_group[0]).issubset(set(list)):
        df.drop(columns=["weekday_sin", 'weekday_cos'], inplace=True)

    if set(feature_group[1]).issubset(set(list)):
        df.drop(columns=['hour_sin', 'hour_cos'], inplace=True)
    print("list of features ranked in importance:")
    print(mi_df)

    return df







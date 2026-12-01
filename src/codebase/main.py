from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils.dataclean import dataClean
from utils.featureSelection import feature_select
from utils.nodegrouping.group_nodes import group_nodes
import pandas as pd

from utils.featureSelection import sequential_selector, mutual,  permutation_selector, RFE_selector, RFECV_selector

# Models til testing, kan fjernes senere når de bliver lavet individuelt
models = {
    "RF": RandomForestRegressor(
        n_estimators=50,
        random_state=42,
        n_jobs=5
    ),

    "GB": GradientBoostingRegressor(
        n_estimators=50,
        random_state=42
    ),

    "NN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(32, 16),
            max_iter=500,
            random_state=42,
            n_iter_no_change=10,
            early_stopping=True
        ))
    ])
}






if __name__ == "__main__":

    # Henter data og cleaner det
    dfs = dataClean()

    
    counter_før = 0
    counter_efter = 0

    df = dfs[10] # Node nr 29

    X = df.iloc[:, :-1] # Features
    Y = df.iloc[:, -1] # Target
        
    # Test train split, kan også ændres senere
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=42, shuffle=False)

    model = models["RF"]
    model.fit(X_train, y_train)
    #predictions = model.predict(X_test)

    y_pred = model.predict(X_test)
    counter_før += mean_absolute_error(y_test, y_pred)
    print("First Model done")

    #---------------------------------------------------------


    grouper = group_nodes(dfs, magnitude_measure="mean")
    X_train_g, y_train_g = grouper.return_groups() 
    print("Grouping done")
    print("Starting training of model...")
    
    model = models["RF"]
    model.fit(X_train_g, y_train_g)
    predictions = model.predict(X_test)

    y_pred = model.predict(X_test)
    counter_efter += mean_absolute_error(y_test, y_pred)

    print("før grouping: ", counter_før/1)
    print("efter grouping: ", counter_efter/1)

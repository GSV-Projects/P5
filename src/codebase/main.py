from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils.dataclean import dataClean
from utils.featureSelection import feature_select
from models.mlp import model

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
    df = dfs[5] # Node (32)

    print()
    

    # Test train split, kan også ændres senere
    #X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    tscv = TimeSeriesSplit(n_splits=5, test_size=96)

    counter_før = 0

    counter_efter = 0

    y = df["Active_power"]
    x = df.drop("Active_power", axis=1)

    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=101, shuffle=False)


    model(X_train, X_test, y_train, y_test)


    #for train_idx, test_idx in tscv.split(df):

            # Split features and target
            #X_train = df.iloc[train_idx, :-1]
            #y_train = df.iloc[train_idx, -1]

            #X_test = df.iloc[test_idx, :-1]
            #y_test = df.iloc[test_idx, -1]


            #df_after_feature_select = feature_select(X, Y, 0.05)
            #print(df_after_feature_select)

            #model = models["RF"]
            #model.fit(X_train, y_train)
            #print("R^2: ",model.score(X_test, y_test))
            #predictions = model.predict(X_test)


            #y_pred = model.predict(X_test)
            #counter_før += mean_absolute_error(y_test, y_pred)

            

    #print("før selection: ", counter_før/5)
    #print("efter selection: ", counter_efter/5)
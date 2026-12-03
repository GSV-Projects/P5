from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils.dataclean import dataClean
from utils.featureSelection import mutual, permutation_selector, RFE_selector, RFECV_selector
from utils.nodegrouping.group_nodes import group_nodes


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

    #df = dfs[3] # Node nr 28
    #df = dfs[7] # Node nr 35
    df = dfs[1] # Node nr 26

     #X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    X = df.iloc[:, :-1] # Features
    Y = df.iloc[:, -1] # Target

    # Test train split, kan ogsÃ¥ Ã¦ndres senere
    

    # Test train split, kan også ændres senere
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.1, shuffle=False)

    counter_før = 0
    counter_efter = 0

    # BEGINNING OF TESTS
    #----------------------------------------------------------------------------------------------
    # TEST 1

    model = models["GB"]
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    counter_før += mean_squared_error(y_test, y_pred)

    #-------------------------------
    # TEST 2

    #feat_X_train, feat_X_test = mutual(X_train, X_test, y_train) # Default threshold 0.05
    feat_X_train, feat_X_test = permutation_selector(model, X_train, X_test, y_test, 0.0001)
    #feat_X_train, feat_X_test = RFE_selector(model, X_train, X_test, y_train)
    #feat_X_train, feat_X_test = RFECV_selector(model, X_train, X_test, y_train)

    model = models["GB"]
    model.fit(feat_X_train, y_train)
    y_pred = model.predict(feat_X_test)

    counter_efter += mean_squared_error(y_test, y_pred)
    #-----------------------------------------------------------------------------------------------

    print("før selection: ", counter_før)
    print("efter selection: ", counter_efter)
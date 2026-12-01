from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error
from utils.dataclean import dataClean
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
    df = dfs[0] # Node nr 1
    

    # Test train split, kan også ændres senere
    #X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
    X = df.iloc[:, :-1] # Features
    Y = df.iloc[:, -1] # Target

    counter_efter = 0
    counter_før = 0

    # Test train split, kan ogsÃ¥ Ã¦ndres senere
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.3, random_state=42, shuffle=False)

    model = models["NN"]
    model.fit(X_train, y_train)
    #print("R^2: ",model.score(X_test, y_test))
    predictions = model.predict(X_test)


    y_pred = model.predict(X_test)
    counter_før += mean_absolute_error(y_test, y_pred)

    #feat_X_train, feat_X_test = permutation_importanceha(model, X_test, X_train, y_test, 0.06)
    feat_X_train, feat_X_test = permutation_selector(model,X_train, X_test, y_test, 0)
    
    #features = ["laggedDay", "laggedWeek", "time", "global_tilted_irradiance_instant", "shortwave_radiation_instant"]

    
    model = models["NN"]
    model.fit(feat_X_train, y_train)
    predictions = model.predict(feat_X_test)


    y_pred = model.predict(feat_X_test)
    counter_efter += mean_absolute_error(y_test, y_pred)
    print("før selection: ", counter_før/1)
    print("efter selection: ", counter_efter/1)
    
    '''
    tscv = TimeSeriesSplit(n_splits=3, test_size=96)

    counter_før = 0

    counter_efter = 0

    for train_idx, test_idx in tscv.split(df):

            # Split features and target
            X_train = df.iloc[train_idx, :-1]
            y_train = df.iloc[train_idx, -1]

            X_test = df.iloc[test_idx, :-1]
            y_test = df.iloc[test_idx, -1]


            #df_after_feature_select = feature_select(X, Y, 0.05)
            #print(df_after_feature_select)

            model = models["RF"]
            model.fit(X_train, y_train)
            #print("R^2: ",model.score(X_test, y_test))
            predictions = model.predict(X_test)


            y_pred = model.predict(X_test)
            counter_før += mean_absolute_error(y_test, y_pred)

            #feat_X_train, feat_X_test = permutation_importanceha(model, X_test, X_train, y_test, 0.06)
            feat_X_train, feat_X_test = permutation_selector(model,X_train, X_test, y_test, 0)
            
            #features = ["laggedDay", "laggedWeek", "time", "global_tilted_irradiance_instant", "shortwave_radiation_instant"]

            
            model = models["RF"]
            model.fit(feat_X_train, y_train)
            predictions = model.predict(feat_X_test)


            y_pred = model.predict(feat_X_test)
            counter_efter += mean_absolute_error(y_test, y_pred)

    print("før selection: ", counter_før/5)
    print("efter selection: ", counter_efter/5)

    '''
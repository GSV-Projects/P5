from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


from utils.dataclean import dataClean
from utils.featureSelection import feature_select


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
    df = dfs[1] # Node nr 1

    X = df.iloc[:, :-1] # Features
    Y = df.iloc[:, -1] # Target


    # Test train split, kan også ændres senere
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

    df_after_feature_select = feature_select(X, Y, 0.05)
    print(df_after_feature_select)
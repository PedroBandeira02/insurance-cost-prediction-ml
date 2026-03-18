import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def avaliar_modelo(X_train, X_test, y_train, y_test, nome_modelo="Modelo"):
    features = [
        "age",
        "bmi",
        "children",
        "smoker_bin",
        "bmi_smoker",
        "age_smoker",
    ]

    colunas_faltantes_train = [coluna for coluna in features if coluna not in X_train.columns]
    colunas_faltantes_test = [coluna for coluna in features if coluna not in X_test.columns]

    if colunas_faltantes_train or colunas_faltantes_test:
        raise ValueError(
            "As features esperadas para o modelo final nao estao disponiveis em "
            f"X_train/X_test. Ausentes em treino: {colunas_faltantes_train}. "
            f"Ausentes em teste: {colunas_faltantes_test}."
        )

    X_train_sel = X_train[features]
    X_test_sel = X_test[features]

    model = LinearRegression()
    model.fit(X_train_sel, y_train)

    y_pred = model.predict(X_test_sel)

    metricas = {
        "R2": r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
    }

    print(f"\nResultados - {nome_modelo}")
    print(
        f"R2: {metricas['R2']:.4f} | "
        f"MAE: {metricas['MAE']:.4f} | "
        f"RMSE: {metricas['RMSE']:.4f}"
    )

    return model, metricas

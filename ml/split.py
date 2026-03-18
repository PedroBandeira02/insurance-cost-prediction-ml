import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


def _cria_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def split_dataset(df_processed: pd.DataFrame):
    df_model = df_processed.copy()

    df_model = df_model.drop(columns="smoker")

    x = df_model.drop(columns="charges")
    y = df_model["charges"]

    x_temp, x_test, y_temp, y_test = train_test_split(
        x, y, test_size=0.15, random_state=0
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_temp, y_temp, test_size=0.15, random_state=0
    )

    colunas_categoricas = [
        coluna for coluna in ["sex", "region"]
        if coluna in x_train.columns
    ]

    if colunas_categoricas:
        encoder = _cria_encoder()
        encoder.fit(x_train[colunas_categoricas])

        colunas_codificadas = encoder.get_feature_names_out(colunas_categoricas)

        def aplica_encoding(x_split: pd.DataFrame) -> pd.DataFrame:
            x_split = x_split.copy()
            encoded = encoder.transform(x_split[colunas_categoricas])
            df_encoded = pd.DataFrame(
                encoded,
                columns=colunas_codificadas,
                index=x_split.index,
            )
            x_split = x_split.drop(columns=colunas_categoricas)
            return pd.concat([x_split, df_encoded], axis=1)

        x_train = aplica_encoding(x_train)
        x_val = aplica_encoding(x_val)
        x_test = aplica_encoding(x_test)

    return x_train, x_val, x_test, y_train, y_val, y_test

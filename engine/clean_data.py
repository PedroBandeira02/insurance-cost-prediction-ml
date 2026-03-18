import pandas as pd

def limpa_arquivo_bruto (df: pd.DataFrame) -> pd.DataFrame:
    df_limpo = df.copy()

    # Padroniza os nomes das colunas para evitar problemas de acesso.
    df_limpo.columns = (
        df_limpo.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    colunas_esperadas = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
    colunas_faltantes = [coluna for coluna in colunas_esperadas if coluna not in df_limpo.columns]
    if colunas_faltantes:
        raise ValueError(f"Colunas obrigatorias ausentes no arquivo bruto: {colunas_faltantes}")

    colunas_texto = ["sex", "smoker", "region"]
    for coluna in colunas_texto:
        df_limpo[coluna] = df_limpo[coluna].astype("string").str.strip().str.lower()

    colunas_numericas = ["age", "bmi", "children", "charges"]
    for coluna in colunas_numericas:
        df_limpo[coluna] = pd.to_numeric(df_limpo[coluna], errors="coerce")

    df_limpo = df_limpo.drop_duplicates()
    df_limpo = df_limpo.dropna(subset=colunas_esperadas)

    categorias_validas = {
        "sex": {"female", "male"},
        "smoker": {"yes", "no"},
        "region": {"southwest", "southeast", "northwest", "northeast"},
    }

    for coluna, valores_validos in categorias_validas.items():
        df_limpo = df_limpo[df_limpo[coluna].isin(valores_validos)]

    # Mantem somente observacoes plausiveis para o problema.
    df_limpo = df_limpo[
        (df_limpo["age"] > 0)
        & (df_limpo["bmi"] > 0)
        & (df_limpo["children"] >= 0)
        & (df_limpo["charges"] >= 0)
    ]

    df_limpo["age"] = df_limpo["age"].astype(int)
    df_limpo["children"] = df_limpo["children"].astype(int)
    df_limpo["bmi"] = df_limpo["bmi"].astype(float)
    df_limpo["charges"] = df_limpo["charges"].astype(float)

    return df_limpo.reset_index(drop=True)

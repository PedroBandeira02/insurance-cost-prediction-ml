from pathlib import Path

import numpy as np
import pandas as pd


def cria_features(
    df: pd.DataFrame,
    output_path: str = r"Data\processed\insurance_processed.csv",
) -> pd.DataFrame:
    df_processed = df.copy()

    colunas_necessarias = ["age", "bmi", "smoker", "charges"]
    colunas_faltantes = [coluna for coluna in colunas_necessarias if coluna not in df_processed.columns]
    if colunas_faltantes:
        raise ValueError(f"Colunas obrigatorias ausentes para engenharia de features: {colunas_faltantes}")

    df_processed["smoker"] = df_processed["smoker"].astype("string").str.strip().str.lower()
    df_processed["smoker_bin"] = df_processed["smoker"].map({"yes": 1, "no": 0})

    if df_processed["smoker_bin"].isna().any():
        raise ValueError("A coluna 'smoker' deve conter apenas os valores 'yes' e 'no'.")

    df_processed["smoker_bin"] = df_processed["smoker_bin"].astype(int)
    df_processed["bmi_smoker"] = df_processed["bmi"] * df_processed["smoker_bin"]
    df_processed["age_smoker"] = df_processed["age"] * df_processed["smoker_bin"]

    if (df_processed["charges"] <= 0).any():
        raise ValueError("A coluna 'charges' deve conter apenas valores positivos para aplicar log.")

    df_processed["charges"] = np.log(df_processed["charges"])

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_processed.to_csv(output_file, index=False)

    return df_processed

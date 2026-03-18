from pathlib import Path
import pickle
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from engine.clean_data import limpa_arquivo_bruto


FEATURES_MODELO = [
    "age",
    "bmi",
    "children",
    "smoker_bin",
    "bmi_smoker",
    "age_smoker",
]


def build_final_df(
    csv_path: str = r"Data\raw\insurance.csv",
    model_path: str = r"ml\artifacts\modelo_final.pkl",
    output_path: str = r"Data\dataset_bi\dataset_enriched.csv",
) -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(csv_path)
    df_final = limpa_arquivo_bruto(df)

    colunas_necessarias = ["age", "sex", "bmi", "children", "smoker", "region", "charges"]
    colunas_faltantes = [coluna for coluna in colunas_necessarias if coluna not in df_final.columns]
    if colunas_faltantes:
        raise ValueError(f"Colunas obrigatorias ausentes no dataset: {colunas_faltantes}")

    df_final["smoker"] = df_final["smoker"].astype("string").str.strip().str.lower()
    df_final["smoker_bin"] = np.where(df_final["smoker"] == "yes", 1, 0)
    df_final["bmi_smoker"] = df_final["bmi"] * df_final["smoker_bin"]
    df_final["age_smoker"] = df_final["age"] * df_final["smoker_bin"]

    model_file = Path(model_path)
    with model_file.open("rb") as file:
        payload = pickle.load(file)

    if isinstance(payload, dict) and "model" in payload:
        modelo = payload["model"]
        features_modelo = payload.get("features", FEATURES_MODELO)
        target_transform = payload.get("target_transform", "log")
    else:
        modelo = payload
        features_modelo = FEATURES_MODELO
        target_transform = "log"

    colunas_faltantes_modelo = [coluna for coluna in features_modelo if coluna not in df_final.columns]
    if colunas_faltantes_modelo:
        raise ValueError(
            f"Colunas necessarias para previsao ausentes no dataset final: {colunas_faltantes_modelo}"
        )

    x_pred = df_final[features_modelo].copy()
    pred_log = modelo.predict(x_pred)
    pred_log = np.asarray(pred_log, dtype=float)

    if target_transform == "log":
        pred_charges = np.exp(pred_log)
    elif target_transform == "log1p":
        pred_charges = np.expm1(pred_log)
    else:
        raise ValueError(f"Transformacao de target nao suportada no artefato: {target_transform}")

    pred_charges = np.clip(pred_charges, a_min=0, a_max=None)

    charges_reais = pd.to_numeric(df_final["charges"], errors="coerce").to_numpy(dtype=float)
    erro = charges_reais - pred_charges
    erro_absoluto = np.abs(erro)
    erro_percentual = np.where(
    charges_reais > 100, 
    (erro_absoluto / charges_reais) * 100,
    np.nan
    )

    df_final["pred_log"] = pred_log
    df_final["pred_charges"] = pred_charges
    df_final["erro"] = erro
    df_final["erro_absoluto"] = erro_absoluto
    df_final["erro_percentual"] = erro_percentual

    colunas_numericas_finais = [
        "age",
        "bmi",
        "children",
        "charges",
        "smoker_bin",
        "bmi_smoker",
        "age_smoker",
        "pred_log",
        "pred_charges",
        "erro",
        "erro_absoluto",
        "erro_percentual",
    ]

    for coluna in colunas_numericas_finais:
        df_final[coluna] = pd.to_numeric(df_final[coluna], errors="coerce")

    df_final = df_final.replace([np.inf, -np.inf], 0)
    df_final = df_final.fillna(0)

    metricas = {
        "R2": r2_score(df_final["charges"], df_final["pred_charges"]),
        "MAE": mean_absolute_error(df_final["charges"], df_final["pred_charges"]),
        "RMSE": np.sqrt(mean_squared_error(df_final["charges"], df_final["pred_charges"])),
    }

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(output_file, index=False)

    return df_final, metricas

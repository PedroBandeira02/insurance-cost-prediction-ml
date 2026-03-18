from pathlib import Path
import pickle


def salvar_melhor_modelo(
    modelo,
    features,
    metricas=None,
    target_transform: str = "log",
    output_path: str = r"ml\artifacts\modelo_final.pkl",
) -> Path:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "model": modelo,
        "features": list(features),
        "metricas": metricas or {},
        "target_transform": target_transform,
    }

    with output_file.open("wb") as file:
        pickle.dump(payload, file)

    return output_file

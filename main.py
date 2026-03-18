from ml.build_final_df import build_final_df
from engine.clean_data import limpa_arquivo_bruto
from engine.data_analitic import analise_dataset
from engine.features import cria_features
from engine.load_data import arquivo_bruto
from ml.evaluate import avaliacao_modelos_lr, avaliacao_modelos_tree
from ml.save_best_model import salvar_melhor_modelo
from ml.split import split_dataset
from ml.test_best_model import avaliar_modelo
from ml.train_models import train_models_lr, train_models_tree


def main() -> None:
    df_bruto = arquivo_bruto()
    print(f"Dataset bruto carregado: {df_bruto.shape[0]} linhas e {df_bruto.shape[1]} colunas.")

    df_limpo = limpa_arquivo_bruto(df_bruto)
    print(f"Dataset limpo: {df_limpo.shape[0]} linhas e {df_limpo.shape[1]} colunas.")

    analise_dataset(df_limpo)

    df_processed = cria_features(df_limpo)
    print(
        "Dataset processado salvo em Data\\processed\\insurance_processed.csv "
        f"com {df_processed.shape[0]} linhas e {df_processed.shape[1]} colunas."
    )

    x_train, x_val, x_test, y_train, y_val, y_test = split_dataset(df_processed)
    print(
        "Split concluido: "
        f"x_train={x_train.shape}, x_val={x_val.shape}, x_test={x_test.shape}."
    )

    lr1, lr2, lr3, lr4 = train_models_lr(x_train, y_train)
    dtr, rfr = train_models_tree(x_train, y_train)
    print("Modelos treinados: 4 regressoes lineares, 1 decision tree e 1 random forest.")

    sumarios_lr = avaliacao_modelos_lr(lr1, lr2, lr3, lr4)
    metricas_dtr, metricas_rfr = avaliacao_modelos_tree(dtr, rfr, x_val, y_val)
    modelo_final, metricas_modelo_final = avaliar_modelo(
        x_train,
        x_test,
        y_train,
        y_test,
        nome_modelo="LinearRegression final com features do lr2",
    )
    features_modelo_final = [
        "age",
        "bmi",
        "children",
        "smoker_bin",
        "bmi_smoker",
        "age_smoker",
    ]
    caminho_modelo = salvar_melhor_modelo(
        modelo_final,
        features_modelo_final,
        metricas_modelo_final,
        target_transform="log",
    )
    _, metricas_dataset_final = build_final_df(
        csv_path=r"Data\raw\insurance.csv",
        model_path=str(caminho_modelo),
        output_path=r"Data\dataset_bi\dataset_enriched.csv",
    )

    print("\nMetricas - Decision Tree")
    for nome, valor in metricas_dtr.items():
        print(f"{nome}: {valor:.4f}")

    print("\nMetricas - Random Forest")
    for nome, valor in metricas_rfr.items():
        print(f"{nome}: {valor:.4f}")

    print("\nMetricas - Modelo Final (teste)")
    for nome, valor in metricas_modelo_final.items():
        print(f"{nome}: {valor:.4f}")

    print(f"\nMelhor modelo salvo em: {caminho_modelo}")
    print("\nMetricas - Dataset final enriquecido")
    for nome, valor in metricas_dataset_final.items():
        print(f"{nome}: {valor:.4f}")
    print(r"Dataset final salvo em: Data\dataset_bi\dataset_enriched.csv")

    print("\nSumarios dos modelos lineares")
    for nome, sumario in sumarios_lr.items():
        print(f"\n{nome}")
        print(sumario)


if __name__ == "__main__":
    main()

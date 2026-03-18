import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm

def analise_dataset (df: pd.DataFrame) -> None:
    if "charges" not in df.columns:
        raise ValueError("O DataFrame precisa conter a coluna 'charges'.")

    sns.set_theme(style="whitegrid")

    variaveis_numericas = [
        coluna for coluna in ["age", "bmi", "children", "charges"]
        if coluna in df.columns
    ]

    if len(variaveis_numericas) < 2:
        raise ValueError("O DataFrame precisa conter 'charges' e ao menos uma variavel numerica explicativa.")

    sns.pairplot(
        data=df[variaveis_numericas],
        x_vars=[coluna for coluna in variaveis_numericas if coluna != "charges"],
        y_vars=["charges"],
        kind="reg",
        plot_kws={"scatter_kws": {"alpha": 0.6}, "line_kws": {"color": "red"}},
        height=4,
        aspect=1.1,
    )
    plt.suptitle("Relacao entre variaveis explicativas numericas e charges", y=1.02, fontsize=14)

    variaveis_categoricas = [
        coluna for coluna in ["sex", "smoker", "region"]
        if coluna in df.columns
    ]

    if variaveis_categoricas:
        fig, axes = plt.subplots(1, len(variaveis_categoricas), figsize=(6 * len(variaveis_categoricas), 5))
        if len(variaveis_categoricas) == 1:
            axes = [axes]

        for eixo, coluna in zip(axes, variaveis_categoricas):
            sns.stripplot(data=df, x=coluna, y="charges", jitter=0.25, alpha=0.45, ax=eixo)
            eixo.set_title(f"{coluna} x charges")
            eixo.set_xlabel(coluna)
            eixo.set_ylabel("charges")
            eixo.tick_params(axis="x", rotation=20)

        fig.suptitle("Relacao entre variaveis categoricas e charges", y=1.02, fontsize=14)
        fig.tight_layout()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df["charges"], kde=True, stat="density", ax=axes[0])
    axes[0].set_title("Distribuicao de charges")
    axes[0].set_xlabel("charges")
    axes[0].set_ylabel("densidade")

    sm.qqplot(df["charges"], line="s", ax=axes[1])
    axes[1].set_title("QQ-plot de charges")
    axes[1].set_xlabel("Quantis teoricos")
    axes[1].set_ylabel("Quantis observados")

    fig.tight_layout()
    plt.show()
    plt.close("all")

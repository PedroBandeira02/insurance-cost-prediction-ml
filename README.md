# 📊 Previsão de Custos de Seguro com Machine Learning

Projeto completo de Data Analytics e Machine Learning com foco em previsão de custos de seguro de saúde e geração de insights acionáveis.

---

## 🎯 Objetivo

Desenvolver um modelo preditivo capaz de estimar o valor de seguro (`charges`) com base no perfil do cliente, além de identificar os principais fatores que impactam esse custo.

O projeto vai além da modelagem, entregando:

- análise estatística
- engenharia de features
- validação de modelo
- dataset enriquecido
- dashboard interativo no Power BI

---

## 🧠 Metodologia

### 🔹 1. Tratamento e Preparação de Dados
- Limpeza e padronização
- Análise exploratória (EDA)
- Identificação de assimetria na variável alvo

### 🔹 2. Transformação
- Aplicação de log em `charges`
- Criação de variáveis derivadas

### 🔹 3. Feature Engineering

- `smoker_bin`
- `bmi_smoker` (interação)
- `age_smoker` (interação)

---

## 🤖 Modelagem

### ✔ OLS (Statsmodels)
- Seleção de variáveis
- Análise de significância
- Comparação via AIC/BIC

### ✔ Linear Regression (Sklearn)
- Validação em dados de teste
- Métricas de desempenho

---

## 🏆 Modelo Final

Features utilizadas:

- age  
- bmi  
- children  
- smoker_bin  
- bmi_smoker  
- age_smoker  

---

## 📊 Performance

| Métrica | Valor |
|--------|------|
| R²     | 0.8376 |
| MAE    | 0.2206 (log) |
| RMSE   | 0.3837 (log) |

📌 O modelo linear superou Random Forest, evidenciando a importância da engenharia de features.

---

## 🧠 Principais Insights

- O fator **smoker** é o maior determinante de custo
- O impacto do **BMI depende fortemente do hábito de fumar**
- A **idade influencia consistentemente o aumento do custo**
- Relações não lineares são capturadas via interações

---

## 📦 Dataset Final

O dataset enriquecido inclui:

- dados originais
- variáveis derivadas
- previsões do modelo
- métricas de erro (absoluto e percentual)

---

## 📊 Dashboard (Power BI)

O dashboard permite:

- Comparação entre valores reais e previstos
- Análise de erro do modelo
- Segmentação por perfil de cliente
- Identificação de padrões de custo

---

## 🗂️ Estrutura do Projeto

```bash
├── data/
│   ├── raw/
│   ├── processed/
│
├── ml/
│   ├── artifacts/
│   │   └── modelo_final.pkl
│
├── notebooks/
├── src/
├── dashboard/
│   └── arquivo.pbix
│
├── README.md
└── .gitignore

🚀 Tecnologias Utilizadas

Python (pandas, numpy)

Scikit-learn

Statsmodels

Power BI


🧠 Filosofia do Projeto

Dados bem estruturados explicam.
Modelos simples bem pensados performam.
Visualização transforma análise em decisão.
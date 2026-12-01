# Trabalho Final de Machine Learning — House Prices (Kaggle)

Dupla: Alan Brum e Vicente Dos Santos Austria
Disciplina: Machine Learning 2026 – 2º PL (UPF) — Prof. Diego Inácio

Desafio: [House Prices – Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
Tarefa: regressão do preço de venda (`SalePrice`) de casas em Ames, Iowa.
Métrica oficial: RMSE entre o logaritmo do preço previsto e o logaritmo do preço real.

## Dados

Os dados não estão neste repositório. Para obtê-los:

1. Entre na competição no Kaggle e aceite as regras.
2. Na aba **Data**, clique em **Download All** e depois em **Download as zip**. O arquivo baixado é `house-prices-advanced-regression-techniques.zip`.

## Como executar

O notebook `house_prices_trabalho_final.ipynb` foi feito no Google Colab.

1. Abra o notebook no Google Colab.
2. No painel **Arquivos** (ícone de pasta, à esquerda), envie o arquivo `house-prices-advanced-regression-techniques.zip` para `/content`.
3. Execute todas as células em ordem (**Ambiente de execução → Executar tudo**).

O notebook roda do início ao fim e gera:

- `submissao_ridge.csv`, `submissao_gbr.csv` e `submissao_nn.csv`, os arquivos de submissão de cada técnica;
- `fig_distribuicao_preco.png`, `fig_area_preco.png`, `fig_curva_perda_nn.png`, `fig_comparacao.png`, `fig_previsto_real_residuos.png` e `fig_importancia_gbr.png`, as figuras usadas no relatório.

Tempo aproximado de execução em CPU: 7 minutos. A busca de hiperparâmetros do Gradient Boosting leva cerca de 3 minutos e a rede neural cerca de 2 minutos.

Para rodar fora do Colab, instale as dependências com `pip install -r requirements.txt` e deixe o zip na mesma pasta do notebook. A primeira célula procura o arquivo nos dois lugares.

## Seções do notebook

| Seção | Conteúdo |
|---|---|
| 1 | Carregamento dos dados |
| 2–3 | Análise exploratória: ausentes, distribuição do preço, significado do NA no dicionário, correlações e outliers |
| 4 | Protocolo único: divisão 80/20 com semente 42, remoção de 2 outliers só do treino e baseline pela mediana |
| 5 | Tentativa 1: Ridge, com pipeline de preparação, GridSearchCV de 5 folds e submissão |
| 6 | Tentativa 2: Gradient Boosting, com GridSearchCV de 5 folds e submissão |
| 7 | Tentativa 3: rede neural MLP em Keras, com 3 configurações, parada antecipada, curvas de perda e submissão |
| 8 | Comparação final (tabela e gráfico), previsto × real, resíduos e versões das bibliotecas |
| 9 | Desvio-padrão na validação cruzada, importância dos atributos (Gradient Boosting), maiores coeficientes (Ridge) e tempo de treino |

## Resultados

Os valores são o RMSE do log do preço.

| Técnica | Treino | Validação | Kaggle (público) |
|---|---|---|---|
| Baseline (mediana) | 0,391 | 0,432 | — |
| Ridge (alpha = 30) | 0,095 | 0,130 | 0,13221 |
| Gradient Boosting (1000 árvores, profundidade 3) | 0,029 | 0,127 | 0,13442 |
| Rede neural (256-128-1, dropout 0,3, L2 0,001) | 0,065 | 0,136 | 0,13475 |

## Reprodutibilidade

Todas as etapas usam a semente fixa `SEMENTE = 42`: a divisão dos dados, os folds, o Gradient Boosting e `keras.utils.set_random_seed`.

Toda transformação que aprende com os dados (mediana, moda, padronização e codificação one-hot) fica dentro de um `Pipeline` ou `ColumnTransformer` ajustado só com os dados de treino.

Versões usadas: pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1, tensorflow 2.21.0, matplotlib 3.10.0 e seaborn 0.13.2.

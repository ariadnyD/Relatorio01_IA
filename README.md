# Pipeline Completo de IA e Machine Learning para E-Commerce

**Aluna:** Ariadny Francisca Dantas Santos  
**Matrícula:** 20240024793  
**Disciplina:** DCT1401 - Inteligência Artificial / Tópicos Avançados de Inteligência Artificial A  
**Instituição:** Universidade Federal do Rio Grande do Norte (UFRN)  
**Dataset:** [Indian E-Commerce Sales Analytics Dataset](https://www.kaggle.com/datasets/jatinkhandelwal112/indian-e-commerce-sales-analytics-dataset)

## Descrição do Projeto

Este repositório reúne a evolução de quatro etapas experimentais desenvolvidas sobre uma mesma base de dados de comércio eletrônico, constituída por aproximadamente 250.000 registros.

O projeto contempla três abordagens principais:

- **Regressão:** previsão do valor total da venda (`Total_Amount`).
- **Classificação binária:** previsão da utilização de cupom (`Usou_Cupom`).
- **Aprendizagem não supervisionada:** redução de dimensionalidade, identificação de agrupamentos e interpretação de perfis comerciais.

### Etapas do Projeto

1. **Etapa 1 — Análise Exploratória e Pré-processamento:** exploração estatística, limpeza, transformação, engenharia e seleção de atributos, além da geração dos conjuntos de dados processados.

2. **Etapa 2 — Sistemas Baseados em Conhecimento e Modelos Clássicos:** implementação e comparação entre Sistema Especialista (regras `SE-ENTÃO`), Árvores de Decisão, Random Forest e Gradient Boosting.

3. **Etapa 3 — Redes Neurais Profundas (MLP em PyTorch):** implementação modular de arquiteturas Multilayer Perceptron, estudo de hiperparâmetros, persistência de modelos, avaliação final e análise de limiar de decisão.

4. **Etapa 4 — Redução de Dimensionalidade e Aprendizagem Não Supervisionada:** aplicação de PCA, t-SNE, K-Means, agrupamento hierárquico e DBSCAN, considerando métricas internas e externas, estabilidade, robustez e interpretação dos agrupamentos.

## Tecnologias Utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- SciPy
- PyTorch
- Matplotlib e Seaborn
- Jupyter Notebook
- Joblib
- PyArrow
- LaTeX

## Estrutura do Repositório

- `data/`
  - `raw/`: arquivos originais do dataset.
  - `processed/`: bases limpas e processadas para regressão e classificação.
  - `unsupervised/`: amostra experimental, padronizador, representações reduzidas, modelos de agrupamento, rótulos e resultados experimentais da Etapa 4.

- `notebooks/`
  - `01` a `04`: análise exploratória, pré-processamento e seleção de atributos.
  - `05` a `09`: Sistema Especialista, Árvores de Decisão, Ensembles e análises comparativas.
  - `10_mlp_regressao.ipynb`: modelo baseline MLP para regressão.
  - `11_mlp_classificacao.ipynb`: modelo baseline MLP para classificação.
  - `12_hiperparametros.ipynb`: estudo sistemático de hiperparâmetros das redes neurais.
  - `13_avaliacao_final.ipynb`: treinamento final, persistência dos modelos e avaliação de desempenho.
  - `14_unsupervised_preprocessing.ipynb`: preparação, seleção de atributos, amostragem e padronização.
  - `15_pca_analysis.ipynb`: variância explicada, componentes principais, reconstrução e influência da padronização.
  - `16_tsne_analysis.ipynb`: projeções bidimensionais, perplexidade e preservação das vizinhanças.
  - `17_kmeans_analysis.ipynb`: seleção do número de clusters e avaliação do K-Means.
  - `18_hierarchical_analysis.ipynb`: dendrogramas, critérios de ligação e agrupamento hierárquico.
  - `19_dbscan_analysis.ipynb`: agrupamento por densidade, seleção de parâmetros e identificação de ruídos.
  - `20_clustering_comparison.ipynb`: comparação integrada, métricas, estabilidade e interpretação dos perfis comerciais.

- `src/`
  - `models.py`: definição modular da classe MLP configurável em PyTorch.
  - `train.py`: divisão dos dados, padronização, controle de sementes e treinamento com early stopping.
  - Demais utilitários, incluindo o motor de inferência do Sistema Especialista.

- `models/`: checkpoints finais das redes neurais para regressão e classificação.

- `rules/`: regras manuais do Sistema Especialista.

- `logs/`: registros experimentais e resultados dos estudos de hiperparâmetros.

- `reports/`
  - `figures/`: gráficos produzidos durante as quatro etapas.
  - `figures/atividade04/`: gráficos de PCA, t-SNE, agrupamentos e análises comparativas.
  - `tables/`: tabelas exportadas com resultados experimentais.

## Como Executar

### 1. Clonar o repositório

```bash
git clone https://github.com/ariadnyD/Relatorio01_IA.git
cd Relatorio01_IA
```

### 2. Criar e ativar o ambiente virtual

Recomenda-se a utilização do Python 3.13.

```bash
python3.13 -m venv venv
source venv/bin/activate
```

No Windows:

```bash
venv\Scripts\activate
```

### 3. Instalar as dependências

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Executar os notebooks

Execute os notebooks da pasta `notebooks/` em ordem numérica, de `01` a `20`, utilizando o ambiente virtual criado.

Os experimentos da Etapa 4 utilizam os dados previamente processados e compartilham uma mesma amostra experimental, garantindo maior consistência e reprodutibilidade nas comparações.

## Principais Resultados Consolidados

### Etapa 1 — Análise Exploratória e Pré-processamento

- Tratamento e integração de aproximadamente 250.000 registros.
- Definição dos problemas de regressão e classificação binária.
- Identificação do desbalanceamento da classificação, com distribuição aproximada de 80% sem cupom e 20% com cupom.
- Identificação de `Original_Price`, `Quantity` e `Pincode` como atributos relevantes nas análises supervisionadas.

### Etapa 2 — Sistema Especialista e Modelos Clássicos

- Implementação de um Sistema Especialista baseado em regras `SE-ENTÃO`.
- Aplicação de Árvores de Decisão, Random Forest e Gradient Boosting.
- Comparação entre a interpretabilidade das regras manuais e a capacidade preditiva dos modelos de Machine Learning.

### Etapa 3 — Redes Neurais MLP em PyTorch

Foram realizados experimentos envolvendo largura, profundidade, funções de ativação, otimizadores, taxa de aprendizado, batch size, dropout e weight decay.

Na classificação, a utilização de `dropout = 0.1` reduziu a perda média em 75,52% em relação ao baseline sem dropout. Na regressão, a configuração com `lr = 5e-4` apresentou elevada estabilidade.

#### Resultados finais — Regressão

| Métrica | Resultado |
|---|---:|
| RMSE | 0.0363 |
| MAE | 0.0127 |
| R² | 0.9987 |

#### Resultados finais — Classificação

| Métrica | Limiar 0.50 |
|---|---:|
| Accuracy | 0.9854 |
| Precision | 1.0000 |
| Recall | 0.9274 |
| F1-score | 0.9623 |
| ROC-AUC | 0.9985 |
| PR-AUC | 0.9952 |

O ajuste do limiar de decisão para `0.25` elevou o F1-score para `0.9723`, com Recall de `0.9539` e Precision de `0.9915`.

Os checkpoints finais foram persistidos e recarregados, reproduzindo as predições originais.

### Etapa 4 — Aprendizagem Não Supervisionada

Os experimentos foram realizados sobre uma amostra aleatória de 5.000 transações, utilizando oito atributos quantitativos:

- `Customer_Age`
- `Total_Orders`
- `Total_Spent`
- `Original_Price`
- `Discount_Percent`
- `Quantity`
- `Shipping_Cost`
- `Weight_kg`

Os atributos foram padronizados com StandardScaler. A variável `Usou_Cupom` foi utilizada exclusivamente como referência externa, sem participar do treinamento dos algoritmos.

#### Redução de dimensionalidade

| Indicador | Resultado |
|---|---:|
| Dimensionalidade original | 8 |
| Componentes PCA selecionadas | 7 |
| Variância preservada | 95,01% |
| Redução dimensional | 12,50% |
| MSE de reconstrução | 0,0499 |
| Variância do PCA bidimensional | 36,17% |
| Melhor perplexidade do t-SNE | 30 |
| Trustworthiness do t-SNE | 0,989249 |

O PCA demonstrou que os atributos apresentam informações relativamente complementares, limitando a possibilidade de uma compressão mais expressiva sem perda de informação.

O t-SNE apresentou elevada preservação das relações locais de vizinhança, sendo utilizado exclusivamente para visualização.

#### Comparação dos algoritmos de agrupamento

| Algoritmo | Espaço | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---:|---:|---:|---:|
| K-Means | Padronizado | 4 | 0,1900 | 1,6918 | 859,88 |
| K-Means | PCA | 4 | 0,1988 | 1,6248 | 928,74 |
| Hierárquico | Padronizado | 2 | 0,3380 | 1,2106 | 746,20 |
| Hierárquico | PCA | 2 | **0,3509** | 1,1729 | 791,47 |
| DBSCAN | Padronizado | 2 | 0,3377 | 1,1903 | 735,81 |
| DBSCAN | PCA | 2 | 0,3492 | **1,1405** | 727,76 |

As métricas foram calculadas nos respectivos espaços de treinamento, desconsiderando os pontos classificados como ruído no DBSCAN.

#### Estabilidade dos agrupamentos

A estabilidade foi avaliada por meio de três subamostragens de 80% dos dados, utilizando o Adjusted Rand Index (ARI).

| Algoritmo | ARI médio — Padronizado | ARI médio — PCA |
|---|---:|---:|
| K-Means | 0,9760 | 0,9809 |
| Hierárquico | 1,0000 | 1,0000 |
| DBSCAN | 0,9945 | 0,9902 |

Todos os algoritmos apresentaram elevada estabilidade nas condições experimentais avaliadas.

#### Perfis comerciais identificados

O K-Means permitiu identificar quatro perfis principais no espaço padronizado:

| Cluster | Transações | Perfil predominante |
|---|---:|---|
| 0 | 813 | Compras em maior quantidade |
| 1 | 2.475 | Menor intensidade de consumo |
| 2 | 338 | Custos logísticos elevados |
| 3 | 1.374 | Maior intensidade de consumo |

O agrupamento hierárquico e o DBSCAN identificaram estruturas semelhantes, destacando um grupo minoritário associado a custos de frete elevados.

A avaliação externa apresentou valores de ARI e NMI próximos de zero, indicando baixa correspondência entre os agrupamentos e a utilização de cupons. Entretanto, os perfis encontrados apresentaram significado comercial relacionado ao consumo e à logística.

## Visualizações

### Variância explicada pelo PCA

![Variância explicada pelo PCA](reports/figures/atividade04/pca_variancia_explicada.pdf)

### Projeções bidimensionais do t-SNE

![Projeções t-SNE](reports/figures/atividade04/tsne_embeddings.pdf)

### Comparação dos agrupamentos

![Comparação PCA e t-SNE](reports/figures/atividade04/comparacao_agrupamentos_pcatsne.pdf)

### Caracterização dos perfis comerciais

![Perfis dos clusters](reports/figures/atividade04/perfil_clusters.pdf)

## Inferência com os Modelos MLP Salvos

Os modelos neurais finais são persistidos via `state_dict`, acompanhados de `model_config`, e carregados em modo de avaliação.

```python
import torch
from src.models import MLP

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

ckpt = torch.load(
    "models/mlp_final_classificacao.pt",
    map_location=device
)

modelo = MLP(**ckpt["model_config"]).to(device)
modelo.load_state_dict(ckpt["state_dict"])
modelo.eval()

with torch.no_grad():
    probs = torch.sigmoid(
        modelo(X_novas_amostras.to(device))
    )
```

As novas amostras devem ser submetidas ao mesmo pré-processamento utilizado durante o treinamento, respeitando a ordem dos atributos e a padronização original.

## Reprodutibilidade

O projeto utiliza sementes aleatórias controladas, persistência de modelos e armazenamento dos resultados intermediários.

A organização modular dos notebooks permite reproduzir as diferentes etapas experimentais, comparar abordagens e reutilizar os dados processados.

## Conclusão

O projeto apresenta um pipeline completo de Inteligência Artificial aplicado ao comércio eletrônico, abrangendo desde a preparação dos dados até a implementação de sistemas especialistas, modelos clássicos, redes neurais e técnicas de aprendizagem não supervisionada.

Os resultados demonstram a complementaridade dessas abordagens, tanto na resolução de problemas preditivos quanto na descoberta de estruturas e perfis comerciais não representados por classes previamente definidas.

## Contato

**Email:** ariadny.dantas.716@ufrn.edu.br

**GitHub:** [ariadnyD](https://github.com/ariadnyD)
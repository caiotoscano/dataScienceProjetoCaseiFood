# Projeto de Ciência de Dados — Case iFood

## 1. Visão Geral

Este projeto foi desenvolvido com base em um case de uma vaga de Cientista de Dados do iFood, com o objetivo de simular um problema real de negócio utilizando técnicas modernas de análise de dados e machine learning.

O foco principal foi entender o comportamento dos clientes, segmentá-los e construir modelos preditivos capazes de identificar padrões relevantes para tomada de decisão.

---

## 2. Objetivos do Projeto

- Realizar análise exploratória dos dados (EDA)
- Criar novas features relevantes para o problema
- Aplicar técnicas de clusterização para segmentação de clientes
- Reduzir dimensionalidade com PCA
- Construir modelos de classificação para prever resposta de clientes
- Avaliar e comparar diferentes algoritmos

---

## 3. Estrutura do Projeto

O projeto foi dividido nas seguintes etapas:

### 3.1 Análise Exploratória de Dados (EDA)

Arquivo: `01_eda.ipynb`

Principais atividades:
- Leitura e inspeção inicial dos dados
- Análise estatística descritiva
- Identificação de outliers
- Análise de variáveis categóricas e numéricas
- Visualizações com Seaborn e Matplotlib

Objetivo:
Compreender a distribuição dos dados e identificar possíveis problemas como valores extremos, inconsistências e relações entre variáveis.

---

### 3.2 Feature Engineering

Durante o processo, foram criadas e ajustadas variáveis para melhorar a capacidade preditiva dos modelos, incluindo:

- Agrupamento de idade (AgeGroup)
- Indicadores de presença de filhos (HasChildren)
- Consolidação de campanhas aceitas (AcceptedCmpTotal)
- Tempo desde cadastro (YearsSinceEnrolled)

Essas transformações ajudaram a simplificar o modelo e capturar melhor o comportamento do cliente.

---

### 3.3 Clusterização

Arquivos:
- `clustering.ipynb`
- `clustering-PCA.ipynb`

#### Metodologia

- Pipeline com transformação de dados:
  - One-Hot Encoding para variáveis categóricas
  - StandardScaler, MinMaxScaler e PowerTransformer para normalização
- Aplicação do algoritmo K-Means
- Definição do número ideal de clusters utilizando:
  - Método do cotovelo (Elbow)
  - Silhouette Score

#### PCA (Principal Component Analysis)

- Redução de dimensionalidade para visualização
- Facilitação da interpretação dos clusters em 2D

#### Resultado

- Segmentação clara dos clientes em grupos com características distintas
- Identificação de padrões de consumo e comportamento

---

### 3.4 Modelagem Preditiva (Classificação)

Arquivos:
- `classification.ipynb`
- `classificationLogReg.ipynb`

#### Problema

Prever a variável `Response` (se o cliente respondeu a campanhas de marketing)

#### Modelos Utilizados

- Dummy Classifier (baseline)
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree

#### Pipeline

- Pré-processamento com ColumnTransformer:
  - One-Hot Encoding
  - Escalonamento (StandardScaler, MinMaxScaler)
  - Transformações de potência
- Balanceamento de classes com:
  - RandomUnderSampler
- Seleção de features:
  - SelectKBest com teste ANOVA (f_classif)

#### Validação

- Validação cruzada estratificada (StratifiedKFold)
- Métricas avaliadas:
  - Precisão
  - Recall
  - ROC Curve
  - Precision-Recall Curve

#### Otimização

- GridSearchCV para ajuste de hiperparâmetros (principalmente no modelo de regressão logística)

---

## 4. Principais Resultados

### Clusterização

- Identificação de diferentes perfis de clientes
- Separação clara entre grupos com diferentes padrões de consumo
- Possibilidade de personalização de estratégias de marketing

### Classificação

- Modelos apresentaram melhora significativa em relação ao baseline
- Regressão logística se destacou pela interpretabilidade e performance consistente
- Balanceamento de classes foi essencial para melhorar recall

---

## 5. Conclusões

- A análise exploratória foi fundamental para direcionar todo o projeto
- Feature engineering teve impacto direto na qualidade dos modelos
- A clusterização permitiu entender melhor o comportamento dos clientes
- Modelos preditivos mostraram potencial para aplicação em campanhas de marketing direcionadas
- O uso de pipelines garantiu organização, reprodutibilidade e escalabilidade

---

## 6. Possíveis Melhorias

- Testar modelos mais avançados (XGBoost, LightGBM)
- Aplicar técnicas mais robustas de balanceamento (SMOTE)
- Realizar validação com dados temporais
- Implementar deploy do modelo em ambiente produtivo
- Criar dashboards interativos para visualização dos clusters

---

## 7. Tecnologias Utilizadas

- Python
- Pandas
- Scikit-learn
- Imbalanced-learn
- Matplotlib
- Seaborn
- PCA (sklearn)
- Jupyter Notebook

---

## 8. Considerações Finais

Este projeto simula um cenário real de negócio, aplicando conceitos essenciais de ciência de dados, desde a exploração até a modelagem preditiva.

Ele demonstra não apenas conhecimento técnico, mas também capacidade de estruturar um problema, interpretar dados e gerar insights relevantes para tomada de decisão.

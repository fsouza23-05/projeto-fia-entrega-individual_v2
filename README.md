# CreditGuard AI - Home Credit Default Risk

Projeto de MLOps com pipeline SQL-first, treinamento supervisionado e aplicação Streamlit para análise de risco de crédito.

## 1. Visão geral

O projeto executa um fluxo ponta a ponta:

1. Bootstrap das tabelas de origem no PostgreSQL (`application_train` e `bureau`)
2. Sanitização e feature engineering em SQL para gerar `clean_data`
3. Geração da ABT (`abt`) também em SQL
4. Treinamento e comparação de modelos com seleção automática por ROC-AUC
5. Persistência de artefatos em `Model/artifacts`
6. Serviço de predição com histórico de análises no banco

## 2. Estrutura do repositório

```text
.
├── README.md
├── requirements.txt
├── app/
│   ├── app.py
│   ├── database.py
│   ├── Dockerfile
│   └── requirements.txt
├── dags/
│   └── homecredit_pipeline_dag.py
├── DataPipeline/
│   ├── initialize_database.py
│   ├── data_sanitization.py
│   ├── abt_transform.py
│   ├── db_integration.py
│   └── config.yaml
├── Model/
│   ├── train.py
│   ├── predict.py
│   ├── config.yaml
│   ├── requirements.txt
│   └── artifacts/
└── MLOps/
   ├── docker-compose.yml
   ├── pipeline_orchestration.py
   └── Readme.md
```

## 3. Pré-requisitos

1. Python 3.11+ (recomendado 3.12 local)
2. Docker e Docker Compose (para execução com Airflow + app)
3. Dados do Kaggle Home Credit Default Risk:
  - `Dados/raw/application_train.csv`
  - `Dados/raw/bureau.csv`

Link da base:

https://www.kaggle.com/competitions/home-credit-default-risk

## 4. Configuração

O arquivo `DataPipeline/config.yaml` define:

1. Paths dos CSVs de origem
2. Conexão com banco (`database_url`)
3. Nomes das tabelas (`application_train`, `bureau`, `clean_data`, `abt`)

O arquivo `Model/config.yaml` define:

1. Parâmetros de experimento (ex.: `quick_run`, `test_size`)
2. Lista de modelos habilitados (`experiment.enabled_models`)
3. Caminhos dos artefatos

Variáveis de ambiente relevantes:

1. `USE_DB=true` para habilitar leitura/escrita no PostgreSQL durante pipeline e treino
2. `DATABASE_URL` para sobrescrever conexão padrão
3. Alternativamente: `DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`

Exemplo local:

```powershell
$env:USE_DB="true"
$env:DATABASE_URL="postgresql+psycopg2://airflow:airflow@localhost:5432/homecredit"
```

## 5. Execução local (sem Docker)

### 5.1 Ambiente

```bash
python -m venv .venv
```

PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Dependências da raiz:

```bash
pip install -r requirements.txt
```

Dependências do app:

```bash
pip install -r app/requirements.txt
```

### 5.2 Pipeline de dados + treino

```bash
python DataPipeline/initialize_database.py
python DataPipeline/data_sanitization.py
python DataPipeline/abt_transform.py
python Model/train.py
```

Observações:

1. `initialize_database.py` faz bootstrap das tabelas `application_train` e `bureau` apenas se estiverem ausentes
2. `data_sanitization.py` e `abt_transform.py` materializam tabelas no banco (`clean_data` e `abt`)
3. `Model/train.py` lê a ABT diretamente do banco

### 5.3 Teste de inferência

```bash
python Model/predict.py
```

### 5.4 Rodar aplicação

```bash
streamlit run app/app.py
```

URL:

http://localhost:8501

## 6. Orquestração com Airflow

DAG: `homecredit_training_pipeline`

Arquivo: `dags/homecredit_pipeline_dag.py`

Ordem das tasks:

1. `initialize_database`
2. `sanitize_data`
3. `build_abt`
4. `train_model`
5. `validate_artifacts`

## 7. Execução com Docker Compose

```bash
docker compose -f MLOps/docker-compose.yml up --build
```

Serviços expostos:

1. Airflow: http://localhost:8080
  - usuário: `admin`
  - senha: `admin`
2. Streamlit: http://localhost:8501

Observação importante para container:

1. O app usa `DATABASE_URL` apontando para o serviço `postgres` no Compose.
2. Sempre rebuildar o `creditguard-app` após alterar dependências do app (`app/requirements.txt`).

## 8. Modelagem e artefatos

Modelos implementados:

1. Dummy
2. Regressão Logística
3. Random Forest
4. XGBoost
5. LightGBM

O treino respeita `experiment.enabled_models` em `Model/config.yaml`.

Configuração padrão atual de modelos habilitados:

1. Dummy
2. Random Forest
3. XGBoost
4. LightGBM

Observação: Regressão Logística permanece implementada e pode ser habilitada no arquivo de configuração.

Artefatos gerados em `Model/artifacts`:

1. `best_model.joblib`
2. `preprocessor.joblib`
3. `raw_feature_names.joblib`
4. `processed_feature_names.joblib`
5. `comparacao_modelos.csv`
6. `metadata_modelo.json`

## 9. Aplicação Streamlit (estado atual)

Funcionalidades disponíveis:

1. Nova análise com dados do cliente
2. Identificação de cliente por nome + CPF
3. Classificação de risco com recomendação operacional
4. Detalhamento da última análise com:
  - métricas de saída
  - payload enviado ao modelo
  - tabela de faixas aceitáveis para aprovação
  - resumo de critérios fora da faixa de referência
5. Histórico de análises persistido no PostgreSQL
6. Campo de pesquisa no histórico por nome ou CPF

Persistência principal no banco:

1. Tabela `consultas_risco_credito`
2. Campos de identificação: `nome_cliente`, `cpf_cliente`, `chave_cliente`
3. Timestamps normalizados para GMT-3 na exibição do histórico
4. Criação/migração leve de schema automática quando necessário

## 10. Solução de problemas comuns

1. `No module named 'xgboost'`:
  - garantir `xgboost` em `app/requirements.txt`
  - rebuild do container do app

2. `relation "consultas_risco_credito" does not exist`:
  - salvar uma análise para disparar criação/migração automática de schema
  - confirmar conexão correta com banco `homecredit`

3. `InFailedSqlTransaction` ao carregar artefatos:
  - preferir artefatos locais em `Model/artifacts`
  - reiniciar processo/container após atualização de código

4. Erro de conexão ao banco dentro do container:
  - usar host `postgres` no `DATABASE_URL` (não `localhost`)

## 11. Referências adicionais

1. Modelagem: `Model/README.md`
2. Arquitetura MLOps: `MLOps/Readme.md`

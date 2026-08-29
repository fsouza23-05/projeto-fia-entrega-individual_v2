# MLOps - CreditGuard AI

## 1. Arquitetura atual

Esta versão do projeto está orientada a banco (SQL-first), com materialização de dados no PostgreSQL e serving via Streamlit.

Fluxo ponta a ponta:

1. Entrada de dados em `Dados/raw/application_train.csv` e `Dados/raw/bureau.csv`
2. Bootstrap das tabelas de origem no banco com `DataPipeline/initialize_database.py`
3. Sanitização e feature engineering em SQL com `DataPipeline/data_sanitization.py` gerando tabela `clean_data`
4. Transformação SQL da ABT com `DataPipeline/abt_transform.py` gerando tabela `abt`
5. Treino e seleção de modelos com `Model/train.py`, lendo ABT do banco
6. Salvamento de artefatos em disco no diretório `Model/artifacts`
7. Predição no app Streamlit (`app/app.py`) com histórico persistido em `consultas_risco_credito`

## 2. Componentes MLOps

### Orquestração

- DAG principal: `dags/homecredit_pipeline_dag.py`
- DAG ID: `homecredit_training_pipeline`
- Ordem de execução:
  1. `initialize_database`
  2. `sanitize_data`
  3. `build_abt`
  4. `train_model`
  5. `validate_artifacts`

### Pipeline de dados

- `DataPipeline/initialize_database.py`: cria tabelas de entrada no banco a partir dos CSVs quando necessário
- `DataPipeline/data_sanitization.py`: gera `clean_data` por SQL (CTEs + agregações de bureau)
- `DataPipeline/abt_transform.py`: gera `abt` por SQL com colunas explícitas
- `DataPipeline/db_integration.py`: integração com PostgreSQL, escrita/leitura e utilitários

### Treinamento e artefatos

- `Model/train.py`:
  - lê dados da tabela `abt`
  - usa `experiment.enabled_models` para definir modelos ativos
  - compara Dummy, Regressão Logística, Random Forest, XGBoost e LightGBM
  - escolhe melhor modelo por ROC-AUC
- artefatos em `Model/artifacts`:
  - `best_model.joblib`
  - `preprocessor.joblib`
  - `raw_feature_names.joblib`
  - `processed_feature_names.joblib`
  - `comparacao_modelos.csv`
  - `metadata_modelo.json`

### Serving

- `app/app.py`:
  - análise de risco por formulário
  - identificação de cliente por nome e CPF
  - detalhamento da análise com faixas operacionais de aprovação
  - histórico com pesquisa por nome ou CPF
- `app/database.py`:
  - criação/migração leve de schema
  - persistência de análises na tabela `consultas_risco_credito`
  - campos de identificação: `nome_cliente`, `cpf_cliente`, `chave_cliente`

## 3. Ambientes de execução

### Docker Compose

Arquivo: `MLOps/docker-compose.yml`

Serviços:

1. `postgres` (database `homecredit`)
2. `airflow-init`
3. `airflow-webserver`
4. `airflow-scheduler`
5. `creditguard-app` (Streamlit)

Subir stack:

```bash
docker compose -f MLOps/docker-compose.yml up --build
```

Endpoints:

- Airflow: http://localhost:8080
- App Streamlit: http://localhost:8501

Credenciais Airflow padrão:

- usuário: `admin`
- senha: `admin`

### Execução local sem Airflow

Fluxo completo:

```bash
python DataPipeline/initialize_database.py
python DataPipeline/data_sanitization.py
python DataPipeline/abt_transform.py
python Model/train.py
```

App:

```bash
streamlit run app/app.py
```

## 4. Monitoramento recomendado

### Dados (data drift)

Monitorar:

- nulos por coluna
- média, mediana e desvio padrão
- PSI das variáveis principais
- variação de distribuição de score e razões financeiras

Colunas críticas:

- `AMT_INCOME_TOTAL`
- `AMT_CREDIT`
- `AMT_ANNUITY`
- `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`
- `CREDIT_INCOME_RATIO`, `ANNUITY_INCOME_RATIO`, `CREDIT_GOODS_RATIO`

### Modelo (performance drift)

Monitorar:

- ROC-AUC
- Recall da classe de inadimplência
- Precision, F1
- taxa de falsos negativos

### Operação

Monitorar:

- disponibilidade de `airflow-webserver` e `airflow-scheduler`
- status da DAG `homecredit_training_pipeline`
- tempo de execução por task
- disponibilidade do `creditguard-app`

## 5. Troubleshooting operacional

1. Erro `No module named 'xgboost'` no app:
   - confirmar dependência em `app/requirements.txt`
   - rebuild do serviço `creditguard-app`

2. Erro `relation consultas_risco_credito does not exist`:
   - executar uma análise no app para acionar criação/migração automática de schema
   - verificar `DATABASE_URL` apontando para `homecredit`

3. Erro `InFailedSqlTransaction` em leitura de artefatos:
   - garantir artefatos locais em `Model/artifacts`
   - reiniciar processo/container para carregar código atualizado

4. Erro de host DB em container:
   - dentro do Compose, usar host `postgres` (não `localhost`)

## 6. Próximos passos

1. Implementar agendamento recorrente da DAG com janela operacional
2. Adicionar testes automatizados para pipeline e app
3. Publicar métricas operacionais em dashboard
4. Evoluir serving para API dedicada (FastAPI) + frontend

## 7. Referências cruzadas

1. Documento principal: `README.md`
2. Modelagem e inferência: `Model/README.md`

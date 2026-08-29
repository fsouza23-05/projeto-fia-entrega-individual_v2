# Model - Home Credit Default Risk

Este módulo concentra treinamento, seleção de modelo e inferência para o projeto CreditGuard AI.

## 1. O que o módulo faz

1. Lê a ABT diretamente do banco (tabela `abt`)
2. Executa pré-processamento com pipeline do scikit-learn
3. Treina e compara os modelos habilitados na configuração
4. Seleciona o melhor por ROC-AUC
5. Salva artefatos em `Model/artifacts`
6. Realiza predição usando os artefatos salvos

## 2. Arquivos principais

- `train.py`: treino e comparação de modelos
- `predict.py`: inferência com modelo vencedor
- `config.yaml`: parâmetros do experimento, modelos e caminhos de artefatos
- `artifacts/`: saída do treino

## 3. Treinamento (estado atual)

O treino em `train.py`:

1. Exige `USE_DB=true` para buscar dados da ABT no PostgreSQL
2. Carrega a tabela `abt` definida em `DataPipeline/config.yaml`
3. Separa target e features
4. Aplica split estratificado treino/teste
5. Aplica:
   - `SimpleImputer(strategy="median")` para numéricas
   - `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")` para categóricas
6. Treina modelos habilitados em `experiment.enabled_models`
7. Ordena resultados por ROC-AUC e salva artefatos

Modelos disponíveis no código:

1. Dummy
2. Regressão Logística
3. Random Forest
4. XGBoost
5. LightGBM

Observação:

- A execução efetiva depende de `experiment.enabled_models` no `Model/config.yaml`.
- Atualmente, o default do projeto está sem Regressão Logística (pode ser habilitada no config).

## 4. Artefatos gerados

Após executar `python Model/train.py`, o módulo gera:

- `Model/artifacts/best_model.joblib`
- `Model/artifacts/preprocessor.joblib`
- `Model/artifacts/raw_feature_names.joblib`
- `Model/artifacts/processed_feature_names.joblib`
- `Model/artifacts/comparacao_modelos.csv`
- `Model/artifacts/metadata_modelo.json`

Aliases legados (quando o vencedor é LightGBM):

- `Model/artifacts/lgbm_balanced_model.joblib`
- `Model/artifacts/features.joblib`

## 5. Inferência (predict.py)

Comportamento atual de carregamento:

1. Prioriza artefatos locais em `Model/artifacts`
2. Se não encontrar local e `USE_DB=true`, tenta fallback em artefatos no banco
3. Para metadados, em falha no banco retorna `{}` sem interromper a predição

Saída de `predict(...)`:

- `prediction` (0 ou 1)
- `probability` (probabilidade de inadimplência)
- `risk_level` (`BAIXO RISCO`, `MÉDIO RISCO`, `ALTO RISCO`)
- `model_name` (nome obtido de `metadata_modelo.json`)

## 6. Como executar

Na raiz do projeto:

```bash
python Model/train.py
```

Teste rápido de inferência:

```bash
python Model/predict.py
```

Exemplo em código:

```python
from Model.predict import predict

resultado = predict(
    {
        "AMT_INCOME_TOTAL": 150000.0,
        "AMT_CREDIT": 300000.0,
        "AMT_ANNUITY": 25000.0,
        "AMT_GOODS_PRICE": 350000.0,
        "DAYS_BIRTH": -(35 * 365),
        "DAYS_EMPLOYED": -(5 * 365),
        "CNT_CHILDREN": 0,
        "EXT_SOURCE_1": 0.50,
        "EXT_SOURCE_2": 0.50,
        "EXT_SOURCE_3": 0.50,
    }
)
print(resultado)
```

## 7. Dependências

Instale dependências específicas do módulo:

```bash
pip install -r Model/requirements.txt
```

Para execução no app, garanta também dependências em `app/requirements.txt`.

## 8. Troubleshooting rápido

1. Erro `No module named 'xgboost'`:
   - instalar dependências do app/model
   - em Docker, rebuildar `creditguard-app`

2. Erro por falta de ABT no treino:
   - executar pipeline de dados antes do treino (`initialize_database`, `data_sanitization`, `abt_transform`)

3. Erro de artefato ausente na predição:
   - executar `python Model/train.py`
   - confirmar arquivos em `Model/artifacts`

## 9. Referências cruzadas

1. Documento principal: `README.md`
2. Arquitetura e operação MLOps: `MLOps/Readme.md`

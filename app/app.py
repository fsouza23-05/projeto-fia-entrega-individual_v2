from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Model.predict import load_metadata, predict  # noqa: E402
from database import (  # noqa: E402
    DatabaseUnavailableError,
    fetch_recent_credit_risk_predictions,
    save_credit_risk_prediction,
)


RISK_RECOMMENDATION = {
    "BAIXO RISCO": "Aprovacao automatica recomendada.",
    "MEDIO RISCO": "Analise complementar recomendada.",
    "ALTO RISCO": "Revisao manual obrigatoria.",
}

st.set_page_config(
    page_title="CreditGuard AI",
    page_icon="💳",
    layout="wide",
)

st.title("💳 CreditGuard AI")
st.subheader("Serviço de predição de inadimplência — Home Credit Default Risk")

st.markdown(
    """
Este app demonstra o deploy do modelo vencedor (**LightGBM**) como serviço de predição.
Preencha os campos principais do cliente e clique em **Analisar Cliente**.
"""
)

metadata = load_metadata()


def normalize_risk_level(value: str) -> str:
    risk_text = (value or "").upper()
    if "BAIXO" in risk_text:
        return "BAIXO RISCO"
    if "ALTO" in risk_text:
        return "ALTO RISCO"
    return "MEDIO RISCO"


def ratio(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def build_approval_criteria(payload: dict) -> pd.DataFrame:
    income = float(payload.get("AMT_INCOME_TOTAL", 0.0))
    credit = float(payload.get("AMT_CREDIT", 0.0))
    annuity = float(payload.get("AMT_ANNUITY", 0.0))
    goods_price = float(payload.get("AMT_GOODS_PRICE", 0.0))
    age_years = abs(int(payload.get("DAYS_BIRTH", 0))) // 365
    employed_years = abs(int(payload.get("DAYS_EMPLOYED", 0))) // 365
    score_1 = float(payload.get("EXT_SOURCE_1", 0.0))
    score_2 = float(payload.get("EXT_SOURCE_2", 0.0))
    score_3 = float(payload.get("EXT_SOURCE_3", 0.0))

    credit_income_ratio = ratio(credit, income)
    annuity_income_ratio = ratio(annuity, income)
    credit_goods_ratio = ratio(credit, goods_price)

    criteria_rows = [
        {
            "Critério": "Idade",
            "Valor do cliente": str(age_years),
            "Faixa aceitável": "21 a 75 anos",
            "Status": "OK" if 21 <= age_years <= 75 else "Fora da faixa",
        },
        {
            "Critério": "Tempo de emprego",
            "Valor do cliente": f"{employed_years} anos",
            "Faixa aceitável": ">= 1 ano",
            "Status": "OK" if employed_years >= 1 else "Fora da faixa",
        },
        {
            "Critério": "Score Bureau 1",
            "Valor do cliente": f"{score_1:.2f}",
            "Faixa aceitável": ">= 0.40",
            "Status": "OK" if score_1 >= 0.40 else "Fora da faixa",
        },
        {
            "Critério": "Score Bureau 2",
            "Valor do cliente": f"{score_2:.2f}",
            "Faixa aceitável": ">= 0.40",
            "Status": "OK" if score_2 >= 0.40 else "Fora da faixa",
        },
        {
            "Critério": "Score Bureau 3",
            "Valor do cliente": f"{score_3:.2f}",
            "Faixa aceitável": ">= 0.40",
            "Status": "OK" if score_3 >= 0.40 else "Fora da faixa",
        },
        {
            "Critério": "Razão crédito/renda",
            "Valor do cliente": f"{credit_income_ratio:.2f}",
            "Faixa aceitável": "<= 3.00",
            "Status": "OK" if credit_income_ratio <= 3.00 else "Fora da faixa",
        },
        {
            "Critério": "Razão parcela/renda",
            "Valor do cliente": f"{annuity_income_ratio:.2f}",
            "Faixa aceitável": "<= 0.30",
            "Status": "OK" if annuity_income_ratio <= 0.30 else "Fora da faixa",
        },
        {
            "Critério": "Razão crédito/bem",
            "Valor do cliente": f"{credit_goods_ratio:.2f}",
            "Faixa aceitável": "<= 1.10",
            "Status": "OK" if credit_goods_ratio <= 1.10 else "Fora da faixa",
        },
    ]

    return pd.DataFrame(criteria_rows)


def normalize_cpf(value: str) -> str:
    return re.sub(r"\D", "", value or "")


def format_cpf(cpf_digits: str) -> str:
    if len(cpf_digits) != 11:
        return cpf_digits
    return f"{cpf_digits[0:3]}.{cpf_digits[3:6]}.{cpf_digits[6:9]}-{cpf_digits[9:11]}"


def build_client_key(nome_cliente: str, cpf_digits: str) -> str:
    normalized_name = " ".join((nome_cliente or "").strip().upper().split())
    return f"{normalized_name}|{cpf_digits}"


def build_payload(
    amt_income_total: float,
    amt_credit: float,
    amt_annuity: float,
    amt_goods_price: float,
    age_years: int,
    employed_years: int,
    cnt_children: int,
    cnt_fam_members: int,
    ext_source_1: float,
    ext_source_2: float,
    ext_source_3: float,
    region_rating_client: int,
) -> dict:
    return {
        "AMT_INCOME_TOTAL": float(amt_income_total),
        "AMT_CREDIT": float(amt_credit),
        "AMT_ANNUITY": float(amt_annuity),
        "AMT_GOODS_PRICE": float(amt_goods_price),
        "DAYS_BIRTH": -(int(age_years) * 365),
        "DAYS_EMPLOYED": -(int(employed_years) * 365),
        "CNT_CHILDREN": int(cnt_children),
        "CNT_FAM_MEMBERS": int(cnt_fam_members),
        "EXT_SOURCE_1": float(ext_source_1),
        "EXT_SOURCE_2": float(ext_source_2),
        "EXT_SOURCE_3": float(ext_source_3),
        "REGION_RATING_CLIENT": int(region_rating_client),
    }


def build_database_record(
    *,
    result: dict,
    payload: dict,
    risk_level: str,
    recommendation: str,
    amt_income_total: float,
    amt_credit: float,
    amt_annuity: float,
    amt_goods_price: float,
    age_years: int,
    employed_years: int,
    cnt_children: int,
    cnt_fam_members: int,
    ext_source_1: float,
    ext_source_2: float,
    ext_source_3: float,
    region_rating_client: int,
    nome_cliente: str,
    cpf_cliente: str,
    chave_cliente: str,
) -> dict:
    return {
        "cenario_demonstracao": "analise_manual",
        "nome_cliente": nome_cliente,
        "cpf_cliente": cpf_cliente,
        "chave_cliente": chave_cliente,
        "nome_modelo": result.get("model_name", "desconhecido"),
        "predicao": int(result["prediction"]),
        "probabilidade_inadimplencia": float(result["probability"]),
        "nivel_risco": risk_level,
        "recomendacao_operacional": recommendation,
        "renda_anual": float(amt_income_total),
        "valor_credito": float(amt_credit),
        "valor_parcela_anuidade": float(amt_annuity),
        "valor_bem": float(amt_goods_price),
        "idade_anos": int(age_years),
        "tempo_emprego_anos": int(employed_years),
        "numero_filhos": int(cnt_children),
        "numero_membros_familia": int(cnt_fam_members),
        "score_bureau_1": float(ext_source_1),
        "score_bureau_2": float(ext_source_2),
        "score_bureau_3": float(ext_source_3),
        "avaliacao_regiao_cliente": int(region_rating_client),
        "indicador_credito_renda": ratio(amt_credit, amt_income_total),
        "indicador_parcela_renda": ratio(amt_annuity, amt_income_total),
        "indicador_credito_bem": ratio(amt_credit, amt_goods_price),
        "indicador_emprego_idade": ratio(employed_years, age_years),
        "payload_entrada": payload,
    }


@st.cache_data(ttl=10)
def load_history(limit: int = 50) -> pd.DataFrame:
    rows = fetch_recent_credit_risk_predictions(limit=limit)
    return pd.DataFrame(rows)


def _metadata_created_at() -> str:
    from datetime import datetime, timedelta, timezone

    metadata_path = ROOT_DIR / "Model" / "artifacts" / "metadata_modelo.json"
    if not metadata_path.exists():
        return "N/A"

    created_at_utc = datetime.fromtimestamp(metadata_path.stat().st_ctime, tz=timezone.utc)
    utc_minus_3 = timezone(timedelta(hours=-3))
    created_at_utc_minus_3 = created_at_utc.astimezone(utc_minus_3)

    return created_at_utc_minus_3.strftime("%Y-%m-%d %H:%M:%S")

training_date = metadata.get("training_date") or _metadata_created_at()

with st.sidebar:
    st.header("Sobre a solução")
    st.markdown(
        """
- **Objetivo:** estimar probabilidade de inadimplência
- **Saída:** probabilidade + classificação de risco
- **Regra de risco:**
  - `< 30%` → **Baixo risco**
  - `30% a 69%` → **Médio risco**
  - `>= 70%` → **Alto risco**
"""
    )
    
    st.divider()
    st.subheader("Última execução")
    st.markdown(
        f"""
- **Modelo:** `{metadata.get("best_model", metadata.get("melhor_modelo", "N/A"))}`
- **ROC-AUC:** `{metadata.get("roc_auc", "N/A")}`
- **Treinado em:** `{training_date}`
"""
    )

if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_payload" not in st.session_state:
    st.session_state["last_payload"] = None
if "last_notice" not in st.session_state:
    st.session_state["last_notice"] = ""

analysis_tab, detail_tab, history_tab = st.tabs([
    "Nova análise",
    "Detalhamento da análise",
    "Histórico de análises",
])

with analysis_tab:
    with st.form("predict_form"):
        st.subheader("Identificacao do cliente")
        id_col1, id_col2 = st.columns(2)
        with id_col1:
            nome_cliente = st.text_input("Nome do cliente", value="")
        with id_col2:
            cpf_cliente_input = st.text_input("CPF", value="", help="Informe somente numeros ou no formato 000.000.000-00")

        st.subheader("Dados para predicao")
        col1, col2, col3 = st.columns(3)

        with col1:
            amt_income_total = st.number_input("Renda anual do cliente", min_value=0.0, value=150000.0, step=1000.0)
            amt_credit = st.number_input("Valor do crédito", min_value=0.0, value=300000.0, step=1000.0)
            amt_annuity = st.number_input("Valor da parcela/anuidade", min_value=0.0, value=25000.0, step=500.0)
            amt_goods_price = st.number_input("Valor do bem", min_value=0.0, value=350000.0, step=1000.0)

        with col2:
            age_years = st.number_input("Idade do cliente", min_value=18, max_value=100, value=35, step=1)
            employed_years = st.number_input("Tempo no emprego (anos)", min_value=0, max_value=60, value=5, step=1)
            cnt_children = st.number_input("Número de filhos", min_value=0, max_value=20, value=0, step=1)
            cnt_fam_members = st.number_input("Número de membros da família", min_value=1, max_value=20, value=2, step=1)

        with col3:
            ext_source_1 = st.slider("Score Bureau 1 (EXT_SOURCE_1)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)
            ext_source_2 = st.slider("Score Bureau 2 (EXT_SOURCE_2)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)
            ext_source_3 = st.slider("Score Bureau 3 (EXT_SOURCE_3)", min_value=0.0, max_value=1.0, value=0.50, step=0.01)
            region_rating_client = st.selectbox("Region rating client", options=[1, 2, 3], index=1)

        submitted = st.form_submit_button("Analisar Cliente")

    if submitted:
        cpf_digits = normalize_cpf(cpf_cliente_input)
        nome_normalizado = " ".join(nome_cliente.strip().split())

        if not nome_normalizado:
            st.error("Informe o nome do cliente para registrar o historico corretamente.")
            st.stop()
        if len(cpf_digits) != 11:
            st.error("CPF invalido. Informe exatamente 11 digitos.")
            st.stop()

        cpf_formatado = format_cpf(cpf_digits)
        chave_cliente = build_client_key(nome_normalizado, cpf_digits)

        payload = build_payload(
            amt_income_total,
            amt_credit,
            amt_annuity,
            amt_goods_price,
            age_years,
            employed_years,
            cnt_children,
            cnt_fam_members,
            ext_source_1,
            ext_source_2,
            ext_source_3,
            region_rating_client,
        )

        try:
            result = predict(payload)
            st.session_state["last_result"] = result
            st.session_state["last_payload"] = payload
            risk_level = normalize_risk_level(result.get("risk_level", ""))
            recommendation = RISK_RECOMMENDATION[risk_level]
            try:
                record = build_database_record(
                    result=result,
                    payload=payload,
                    risk_level=risk_level,
                    recommendation=recommendation,
                    amt_income_total=amt_income_total,
                    amt_credit=amt_credit,
                    amt_annuity=amt_annuity,
                    amt_goods_price=amt_goods_price,
                    age_years=age_years,
                    employed_years=employed_years,
                    cnt_children=cnt_children,
                    cnt_fam_members=cnt_fam_members,
                    ext_source_1=ext_source_1,
                    ext_source_2=ext_source_2,
                    ext_source_3=ext_source_3,
                    region_rating_client=region_rating_client,
                    nome_cliente=nome_normalizado,
                    cpf_cliente=cpf_formatado,
                    chave_cliente=chave_cliente,
                )
                prediction_id = save_credit_risk_prediction(record)
                st.session_state["last_notice"] = f"Análise salva no banco com ID {prediction_id}."
                st.cache_data.clear()
            except DatabaseUnavailableError as exc:
                st.session_state["last_notice"] = f"Análise executada, mas sem persistência no banco: {exc}"

            st.success("Análise executada com sucesso.")
        except Exception as exc:
            st.error(f"Falha ao executar análise: {exc}")

with detail_tab:
    st.subheader("Detalhamento da última análise")
    if st.session_state.get("last_notice"):
        st.info(st.session_state["last_notice"])

    result = st.session_state.get("last_result")
    payload = st.session_state.get("last_payload")

    if not result:
        st.info("Nenhuma análise executada ainda.")
    else:
        probability = float(result["probability"])
        risk_level = normalize_risk_level(result.get("risk_level", ""))
        recommendation = RISK_RECOMMENDATION[risk_level]

        m1, m2, m3 = st.columns(3)
        m1.metric("Predição", "Inadimplente" if int(result["prediction"]) == 1 else "Adimplente")
        m2.metric("Probabilidade de inadimplência", f"{probability:.2%}")
        m3.metric("Nível de risco", risk_level)

        if risk_level == "BAIXO RISCO":
            st.success(f"Recomendação: {recommendation}")
        elif risk_level == "MEDIO RISCO":
            st.warning(f"Recomendação: {recommendation}")
        else:
            st.error(f"Recomendação: {recommendation}")

        with st.expander("Payload enviado ao modelo"):
            st.json(payload)

        st.markdown("### Faixas aceitáveis para aprovação")
        criteria_table = build_approval_criteria(payload)
        st.dataframe(criteria_table, use_container_width=True, hide_index=True)

        outside_count = int((criteria_table["Status"] == "Fora da faixa").sum())
        if outside_count == 0:
            st.success("Cliente dentro das faixas operacionais de referência para aprovação.")
        else:
            st.warning(
                f"Cliente com {outside_count} critério(s) fora da faixa de referência. "
                "Recomendado manter análise complementar."
            )
        st.caption("As faixas acima são referências operacionais para apoio à decisão e não substituem a predição do modelo.")

with history_tab:
    st.subheader("Histórico de análises executadas")
    try:
        history = load_history(limit=100)
        search_term = st.text_input(
            "Pesquisar cliente (nome ou CPF)",
            value="",
            placeholder="Ex.: Maria Silva ou 123.456.789-00",
        )

        if not history.empty:
            normalized_search = search_term.strip().lower()
            normalized_search_cpf = normalize_cpf(search_term)

            if normalized_search:
                name_series = history.get("nome_cliente", pd.Series(index=history.index, dtype="object"))
                name_series = name_series.fillna("").astype(str).str.lower()

                cpf_series = history.get("cpf_cliente", pd.Series(index=history.index, dtype="object"))
                cpf_series = cpf_series.fillna("").astype(str).map(normalize_cpf)

                filter_mask = name_series.str.contains(normalized_search, na=False)
                if normalized_search_cpf:
                    filter_mask = filter_mask | cpf_series.str.contains(normalized_search_cpf, na=False)

                history = history[filter_mask]

        if history.empty:
            st.info("Nenhuma análise persistida no banco ainda.")
        else:
            display_history = history.rename(
                columns={
                    "id": "ID",
                    "criado_em": "Criado em",
                    "cenario": "Cenário",
                    "chave_cliente": "Chave cliente",
                    "nome_cliente": "Nome cliente",
                    "cpf_cliente": "CPF",
                    "modelo": "Modelo",
                    "probabilidade": "Probabilidade",
                    "risco": "Risco",
                    "predicao": "Predição",
                    "renda_anual": "Renda anual",
                    "valor_credito": "Valor crédito",
                }
            )
            if "Probabilidade" in display_history.columns:
                display_history["Probabilidade"] = display_history["Probabilidade"].map(
                    lambda value: f"{float(value):.2%}" if pd.notnull(value) else ""
                )
            st.dataframe(display_history, use_container_width=True, hide_index=True)
    except DatabaseUnavailableError as exc:
        st.error(str(exc))

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

INFINITO = float("inf")


# ---------------------------------------------------------------------------
# Utilitários
# ---------------------------------------------------------------------------

class Formatador:
    """Formatação de números no padrão brasileiro."""

    @staticmethod
    def num(valor: float, casas: int = 2) -> str:
        """7829.25 -> 7.829,25"""
        return f"{valor:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")

    @classmethod
    def brl(cls, valor: float) -> str:
        """1234.5 -> R$ 1.234,50"""
        return "R$ " + cls.num(valor)


class ServicoIrradiancia:
    """Busca a irradiação solar média diária na API Open-Meteo."""

    URL = "https://api.open-meteo.com/v1/forecast"

    @staticmethod
    @st.cache_data(ttl=3600, show_spinner=False)
    def buscar(lat: float, lon: float) -> float | None:
        """Irradiação média diária (kWh/m²/dia) dos últimos 30 dias."""
        params = {
            "latitude": lat,
            "longitude": lon,
            "daily": "shortwave_radiation_sum",
            "past_days": 30,
            "forecast_days": 1,
            "timezone": "auto",
        }
        try:
            resp = requests.get(ServicoIrradiancia.URL, params=params, timeout=10)
            resp.raise_for_status()
            valores = resp.json().get("daily", {}).get("shortwave_radiation_sum", [])
            validos = [v for v in valores if isinstance(v, (int, float))]
            if not validos:
                return None
            return round((sum(validos) / len(validos)) / 3.6, 2)
        except requests.RequestException:
            return None


# ---------------------------------------------------------------------------
# Modelos de dados
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ParametrosSistema:
    """Dados físicos e de custo do sistema fotovoltaico."""

    paineis: int
    preco_painel: float
    custo_instalacao: float
    capacidade_painel: float  # kW por painel
    irradiancia: float        # kWh/m²/dia
    taxa_desempenho: float    # decimal (0.78 = 78%)

    @property
    def potencia_total(self) -> float:
        """Potência total instalada, em kW."""
        return self.capacidade_painel * self.paineis

    @property
    def custo_paineis(self) -> float:
        return self.paineis * self.preco_painel


@dataclass(frozen=True)
class ParametrosProjecao:
    """Premissas financeiras da projeção no tempo."""

    custo_kwh: float
    degradacao: float  # decimal ao ano
    reajuste: float    # decimal ao ano
    vida_util: int     # anos


@dataclass
class ItemInvestimento:
    item: str
    valor: float


@dataclass
class CenarioEnergia:
    cenario: str
    irradiancia: float
    energia_gerada: float


@dataclass
class CenarioRetorno:
    cenario: str
    energia: float
    economia_anual: float
    economia_total: float
    payback: float
    economias: list[float] = field(repr=False)

    @property
    def payback_infinito(self) -> bool:
        return self.payback == INFINITO

    @property
    def acumulado(self) -> list[float]:
        """Economia acumulada ano a ano."""
        total, serie = 0.0, []
        for e in self.economias:
            total += e
            serie.append(total)
        return serie


@dataclass
class ResultadoAnalise:
    """Tudo que a interface precisa exibir."""

    valor_investimento: float
    itens_investimento: list[ItemInvestimento]
    energia_media: float
    cenarios_energia: list[CenarioEnergia]
    economia_media: float
    cenarios_retorno: list[CenarioRetorno]

    @property
    def moderado(self) -> CenarioRetorno:
        return next(c for c in self.cenarios_retorno if c.cenario == "Moderado")


# ---------------------------------------------------------------------------
# Cálculos
# ---------------------------------------------------------------------------

class CalculadoraSolar:
    """Calcula investimento, energia gerada e retorno financeiro."""

    # (rótulo, multiplicador de irradiância)
    CENARIOS_IRRADIANCIA = (("Normal", 1.0), ("+10%", 1.1), ("-10%", 0.9))
    # menos sol = conservador, sol normal = moderado, mais sol = otimista
    ROTULOS_RETORNO = {"-10%": "Conservador", "Normal": "Moderado", "+10%": "Otimista"}

    def __init__(self, sistema: ParametrosSistema, projecao: ParametrosProjecao):
        self.sistema = sistema
        self.projecao = projecao

    def investimento(self) -> tuple[float, list[ItemInvestimento]]:
        """Custo total: painéis + inversor, estrutura e instalação."""
        s = self.sistema
        itens = [
            ItemInvestimento("Painéis", s.custo_paineis),
            ItemInvestimento("Inversor, estrutura e instalação", s.custo_instalacao),
        ]
        return sum(i.valor for i in itens), itens

    def energia(self) -> tuple[float, list[CenarioEnergia]]:
        """Energia gerada por ano em três cenários de irradiância.

        energia (kWh/ano) = irradiância x potência total (kW) x 365 x taxa de desempenho
        """
        s = self.sistema
        cenarios = [
            CenarioEnergia(
                cenario=rotulo,
                irradiancia=s.irradiancia * mult,
                energia_gerada=s.irradiancia * mult * s.potencia_total * 365 * s.taxa_desempenho,
            )
            for rotulo, mult in self.CENARIOS_IRRADIANCIA
        ]
        media = sum(c.energia_gerada for c in cenarios) / len(cenarios)
        return media, cenarios

    @staticmethod
    def calcular_payback(valor_investimento: float, economias: list[float]) -> float:
        """Ano em que a economia acumulada cobre o investimento (com interpolação linear)."""
        acumulado = 0.0
        for ano, economia in enumerate(economias, start=1):
            if economia > 0 and acumulado + economia >= valor_investimento:
                falta = valor_investimento - acumulado
                return (ano - 1) + falta / economia
            acumulado += economia
        return INFINITO

    def retorno_financeiro(
        self, valor_investimento: float, cenarios_energia: list[CenarioEnergia]
    ) -> tuple[float, list[CenarioRetorno]]:
        """Economia ano a ano e payback de cada cenário.

        economia no ano n = energia do 1º ano x (1 - degradação)^(n-1)
                            x preço do kWh x (1 + reajuste)^(n-1)
        """
        p = self.projecao
        por_cenario = {c.cenario: c.energia_gerada for c in cenarios_energia}

        resultados = []
        for chave, rotulo in self.ROTULOS_RETORNO.items():
            energia_ano = por_cenario[chave]
            economias = [
                energia_ano * (1 - p.degradacao) ** (n - 1)
                * p.custo_kwh * (1 + p.reajuste) ** (n - 1)
                for n in range(1, p.vida_util + 1)
            ]
            resultados.append(CenarioRetorno(
                cenario=rotulo,
                energia=energia_ano,
                economia_anual=economias[0],
                economia_total=sum(economias),
                payback=self.calcular_payback(valor_investimento, economias),
                economias=economias,
            ))

        media = sum(r.economia_anual for r in resultados) / len(resultados)
        return media, resultados

    def calcular(self) -> ResultadoAnalise:
        valor_investimento, itens = self.investimento()
        energia_media, cen_energia = self.energia()
        economia_media, cen_retorno = self.retorno_financeiro(valor_investimento, cen_energia)
        return ResultadoAnalise(
            valor_investimento=valor_investimento,
            itens_investimento=itens,
            energia_media=energia_media,
            cenarios_energia=cen_energia,
            economia_media=economia_media,
            cenarios_retorno=cen_retorno,
        )


# ---------------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------------

class GeradorGraficos:
    """Constrói as figuras Plotly a partir do resultado da análise."""

    TEMPLATE = "plotly_white"

    def __init__(self, fmt: type[Formatador] = Formatador):
        self.fmt = fmt

    def investimento(self, itens: list[ItemInvestimento]) -> go.Figure:
        valores = [i.valor for i in itens]
        fig = go.Figure(go.Bar(
            x=[i.item for i in itens], y=valores,
            text=[self.fmt.brl(v) for v in valores], textposition="auto"))
        fig.update_layout(title="Composição do Investimento",
                          yaxis_title="Valor (R$)", template=self.TEMPLATE)
        return fig

    def energia(self, cenarios: list[CenarioEnergia]) -> go.Figure:
        energias = [c.energia_gerada for c in cenarios]
        fig = go.Figure(go.Bar(
            x=[c.cenario for c in cenarios], y=energias,
            text=[f"{self.fmt.num(v)} kWh" for v in energias], textposition="auto"))
        fig.update_layout(
            title="Energia Gerada Anualmente por Cenário de Irradiância",
            xaxis_title="Cenário de Irradiância",
            yaxis_title="Energia Gerada (kWh/ano)",
            template=self.TEMPLATE)
        return fig

    def retorno(self, cenarios: list[CenarioRetorno]) -> go.Figure:
        nomes = [c.cenario for c in cenarios]
        economias = [c.economia_anual for c in cenarios]
        paybacks = [c.payback for c in cenarios]

        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=("Economia Anual (R$)", "Tempo de Payback (anos)"))
        fig.add_trace(go.Bar(
            x=nomes, y=economias, text=[self.fmt.brl(v) for v in economias],
            textposition="auto", name="Economia Anual"), row=1, col=1)
        fig.add_trace(go.Bar(
            x=nomes, y=[0 if v == INFINITO else v for v in paybacks],
            text=["∞" if v == INFINITO else f"{self.fmt.num(v, 1)} anos" for v in paybacks],
            textposition="auto", name="Payback"), row=1, col=2)
        fig.update_layout(title="Retorno Financeiro por Cenário",
                          showlegend=False, template=self.TEMPLATE)
        return fig

    def acumulado(self, cenarios: list[CenarioRetorno], valor_investimento: float) -> go.Figure:
        """Economia acumulada; o payback é onde a linha cruza o investimento."""
        fig = go.Figure()
        for c in cenarios:
            serie = c.acumulado
            fig.add_trace(go.Scatter(
                x=list(range(1, len(serie) + 1)), y=serie,
                mode="lines+markers", name=c.cenario,
                hovertemplate="Ano %{x}<br>%{customdata}<extra></extra>",
                customdata=[self.fmt.brl(v) for v in serie]))
        fig.add_hline(y=valor_investimento, line_dash="dash",
                      annotation_text=f"Investimento: {self.fmt.brl(valor_investimento)}",
                      annotation_position="top left")
        fig.update_layout(
            title="Economia Acumulada ao Longo dos Anos",
            xaxis_title="Ano", yaxis_title="Economia acumulada (R$)",
            template=self.TEMPLATE, hovermode="x unified")
        return fig


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------

class AplicativoSolar:
    """Interface Streamlit: lê os dados, chama a calculadora e exibe os resultados."""

    LIMITE_INVESTIMENTO_ALTO = 30000

    def __init__(self):
        self.fmt = Formatador
        self.graficos = GeradorGraficos(self.fmt)

    # --- entrada de dados -------------------------------------------------

    def _ler_parametros(self) -> tuple[ParametrosSistema, ParametrosProjecao]:
        """Desenha a barra lateral e devolve os parâmetros informados."""
        with st.sidebar:
            st.header("Dados do sistema")
            paineis = st.number_input("Número de painéis solares",
                                      min_value=1, value=10, step=1)
            preco_painel = st.number_input("Preço por painel (R$)",
                                           min_value=0.0, value=1500.0, step=50.0)
            custo_instalacao = st.number_input("Inversor, estrutura e instalação (R$)",
                                               min_value=0.0, value=15000.0, step=500.0)
            capacidade_painel = st.number_input("Capacidade de cada painel (kW)",
                                                min_value=0.0, value=0.55,
                                                step=0.05, format="%.2f")
            custo_kwh = st.number_input("Custo do kWh (R$)", min_value=0.0, value=0.85,
                                        step=0.01, format="%.2f")

            with st.expander("Buscar irradiância pela API"):
                lat = st.number_input("Latitude", value=-22.9068, format="%.4f")
                lon = st.number_input("Longitude", value=-43.1729, format="%.4f")
                irr_api = ServicoIrradiancia.buscar(lat, lon)
                if irr_api is not None:
                    st.caption(f"API: {self.fmt.num(irr_api)} kWh/m²/dia")

            valor_inicial_irr = float(irr_api) if irr_api is not None else 5.0
            irradiancia = st.number_input("Irradiância média local (kWh/m²/dia)",
                                          min_value=0.0, value=valor_inicial_irr,
                                          step=0.1, format="%.2f")
            taxa_desempenho = st.slider(
                "Taxa de desempenho do sistema (%)", min_value=60, max_value=90, value=78,
                help="Desconta perdas no inversor, temperatura, sujeira e cabos. "
                     "O normal fica entre 75% e 80%.") / 100

            st.header("Projeção no tempo")
            degradacao = st.number_input(
                "Perda de rendimento dos painéis por ano (%)",
                min_value=0.0, max_value=5.0, value=0.5, step=0.1, format="%.1f",
                help="Os painéis geram um pouco menos a cada ano. "
                     "Confira o valor na garantia do fabricante.") / 100
            reajuste = st.number_input(
                "Reajuste anual da tarifa de energia (%)",
                min_value=0.0, max_value=30.0, value=5.0, step=0.5, format="%.1f",
                help="Quanto a conta de luz sobe por ano, em média. "
                     "Use 0 para ignorar o reajuste.") / 100
            vida_util = st.number_input("Vida útil do sistema (anos)",
                                        min_value=1, max_value=40, value=25, step=1)

        sistema = ParametrosSistema(
            paineis=paineis, preco_painel=preco_painel,
            custo_instalacao=custo_instalacao, capacidade_painel=capacidade_painel,
            irradiancia=irradiancia, taxa_desempenho=taxa_desempenho)
        projecao = ParametrosProjecao(
            custo_kwh=custo_kwh, degradacao=degradacao,
            reajuste=reajuste, vida_util=int(vida_util))
        return sistema, projecao

    # --- blocos da página -------------------------------------------------

    def _exibir_alerta(self, res: ResultadoAnalise) -> None:
        valor = self.fmt.brl(res.valor_investimento)
        if res.valor_investimento > self.LIMITE_INVESTIMENTO_ALTO:
            st.warning(f"O investimento é alto (maior que R$ 30.000): {valor}")
        else:
            st.success(f"O investimento é baixo (menor ou igual a R$ 30.000): {valor}")

    def _exibir_resumo(self, res: ResultadoAnalise, vida_util: int) -> None:
        st.subheader("Resumo final")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Investimento total", self.fmt.brl(res.valor_investimento))
        c2.metric("Energia média gerada", f"{self.fmt.num(res.energia_media)} kWh/ano")
        c3.metric("Economia no 1º ano", self.fmt.brl(res.economia_media))
        moderado = res.moderado
        payback = (f"mais de {vida_util} anos" if moderado.payback_infinito
                   else f"{self.fmt.num(moderado.payback, 1)} anos")
        c4.metric("Payback (cenário moderado)", payback)

    def _aba_investimento(self, res: ResultadoAnalise) -> None:
        df = pd.DataFrame([asdict(i) for i in res.itens_investimento]).rename(
            columns={"item": "Item", "valor": "Valor"})
        df["Valor"] = df["Valor"].map(self.fmt.brl)
        st.dataframe(df, hide_index=True, width="stretch")
        st.plotly_chart(self.graficos.investimento(res.itens_investimento), width="stretch")

    def _aba_energia(self, res: ResultadoAnalise) -> None:
        df = pd.DataFrame([asdict(c) for c in res.cenarios_energia]).rename(columns={
            "cenario": "Cenário", "irradiancia": "Irradiância (kWh/m²/dia)",
            "energia_gerada": "Energia (kWh)"})
        df["Irradiância (kWh/m²/dia)"] = df["Irradiância (kWh/m²/dia)"].map(self.fmt.num)
        df["Energia (kWh)"] = df["Energia (kWh)"].map(self.fmt.num)
        st.dataframe(df, hide_index=True, width="stretch")
        st.plotly_chart(self.graficos.energia(res.cenarios_energia), width="stretch")

    def _aba_retorno(self, res: ResultadoAnalise, vida_util: int) -> None:
        col_total = f"Economia em {vida_util} anos"
        df = pd.DataFrame([asdict(c) for c in res.cenarios_retorno]).drop(
            columns="economias").rename(columns={
                "cenario": "Cenário", "energia": "Energia no 1º ano (kWh)",
                "economia_anual": "Economia no 1º ano",
                "economia_total": col_total, "payback": "Payback (anos)"})
        df["Energia no 1º ano (kWh)"] = df["Energia no 1º ano (kWh)"].map(self.fmt.num)
        df["Economia no 1º ano"] = df["Economia no 1º ano"].map(self.fmt.brl)
        df[col_total] = df[col_total].map(self.fmt.brl)
        df["Payback (anos)"] = df["Payback (anos)"].map(
            lambda v: "∞" if v == INFINITO else self.fmt.num(v, 1))
        st.dataframe(df, hide_index=True, width="stretch")
        st.plotly_chart(self.graficos.retorno(res.cenarios_retorno), width="stretch")

    # --- execução ---------------------------------------------------------

    def executar(self) -> None:
        st.set_page_config(page_title="Análise de Energia Solar",
                           page_icon="☀️", layout="wide")
        st.title("Sistema de Análise de Energia Solar Fotovoltaica")

        sistema, projecao = self._ler_parametros()
        res = CalculadoraSolar(sistema, projecao).calcular()

        self._exibir_alerta(res)
        self._exibir_resumo(res, projecao.vida_util)

        aba_inv, aba_ene, aba_ret = st.tabs(
            ["Investimento", "Energia gerada", "Retorno financeiro"])
        with aba_inv:
            self._aba_investimento(res)
        with aba_ene:
            self._aba_energia(res)
        with aba_ret:
            self._aba_retorno(res, projecao.vida_util)


if __name__ == "__main__":
    AplicativoSolar().executar()

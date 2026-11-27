"""
Apresentação dos resultados no Streamlit.

Layout em duas camadas, para o site continuar limpo:
  - sempre visível: imagem anotada, soma total e o valor de cada dado;
  - opcional (liga/desliga): abas com cada etapa do pipeline, na ordem em que
    o sistema trabalha. Cada aba mostra UMA ideia, com uma legenda curta.
"""
import cv2
import pandas as pd
import streamlit as st


def _rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def mostrar(img, legenda=None):
    """st.image esticada na coluna (compatível com versões novas e antigas do Streamlit)."""
    try:
        st.image(_rgb(img), caption=legenda, width="stretch")
    except Exception:
        st.image(_rgb(img), caption=legenda, use_container_width=True)


def _png(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


# --------------------------------------------------------------------------
# Camada 1: resultado
# --------------------------------------------------------------------------
def mostrar_resultado(res, mostrar_etapas=True):
    col_img, col_info = st.columns([3, 2])
    with col_img:
        mostrar(res.imagem_anotada)
    with col_info:
        m1, m2 = st.columns(2)
        m1.metric("Soma total", res.soma)
        m2.metric("Dados detectados", len(res.dados))
        if not res.dados:
            st.warning("Nenhum dado detectado. Veja as etapas abaixo para entender o motivo "
                       "ou tente outra foto (boa luz, dados bem visíveis).")
        for i, d in enumerate(res.dados, 1):
            st.markdown(f"**Dado {i}:** {d.valor} · {d.tipo}")
        st.download_button("Baixar imagem anotada", _png(res.imagem_anotada),
                           file_name="resultado.png", mime="image/png")

    if mostrar_etapas:
        mostrar_etapas_do_pipeline(res)


# --------------------------------------------------------------------------
# Camada 2: etapas do pipeline
# --------------------------------------------------------------------------
def mostrar_etapas_do_pipeline(res):
    e = res.etapas
    if "tempos" not in e:
        st.info("Esta execução não guardou os detalhes das etapas.")
        return
    st.subheader("Como o sistema chegou a esse resultado")
    abas = st.tabs(["1 · Entrada", "2 · Fundo", "3 · Regiões", "4 · Validação",
                    "5 · Cada dado", "6 · Soma e tempos"])
    with abas[0]:
        _aba_entrada(e)
    with abas[1]:
        _aba_fundo(e)
    with abas[2]:
        _aba_regioes(e)
    with abas[3]:
        _aba_validacao(e)
    with abas[4]:
        _aba_dados(res)
    with abas[5]:
        _aba_soma(res)


def _aba_entrada(e):
    h0, w0 = e["tamanho_original"]
    h, w = e["original"].shape[:2]
    c1, c2 = st.columns([3, 1])
    with c1:
        mostrar(e["original"])
    with c2:
        st.metric("Tamanho original", f"{w0} × {h0}")
        st.metric("Tamanho processado", f"{w} × {h}")
    st.caption("A imagem é reduzida para no máximo 1400 px de largura (se for maior) e "
               "suavizada com um blur gaussiano antes de qualquer medição, para reduzir ruído.")


def _aba_fundo(e):
    st.caption("O fundo é descrito pelos tons dominantes da borda da imagem (faixa clara à esquerda). "
               "Cada pixel recebe uma nota de quão diferente do fundo ele é: quanto mais claro o mapa, "
               "maior a diferença. Dois mapas são usados porque nenhum serve para todos os fundos.")
    c1, c2, c3 = st.columns(3)
    with c1:
        mostrar(e["borda_amostrada"], "Borda usada para descrever o fundo")
    with c2:
        mostrar(e["mapa_lab"], "Cor + luz (acha dados escuros)")
    with c3:
        mostrar(e["mapa_croma"], "Só cor (ignora sombras)")
    if "paleta" in e:
        mostrar(e["paleta"], f"Tons de fundo detectados: {e['n_tons']} (picos do histograma de cor das bordas)")


def _aba_regioes(e):
    st.caption("Cada mapa é binarizado com vários limiares (múltiplos do ruído do fundo) e limpo com "
               "operações morfológicas. Os contornos resultantes são as regiões candidatas. "
               "Elas ainda incluem sombras: quem decide o que é dado vem depois.")
    c1, c2 = st.columns([3, 1])
    with c1:
        mostrar(e["regioes_img"])
    with c2:
        st.metric("Regiões candidatas", e["n_regioes"])
    with st.expander("Limiares usados"):
        tabela = pd.DataFrame(e["limiares"], columns=["Mapa", "Múltiplo do ruído", "Limiar", "Regiões novas"])
        st.dataframe(tabela, hide_index=True)


def _aba_validacao(e):
    st.caption("Dentro de cada região o sistema levanta hipóteses de onde está o corpo do dado (pelas cores "
               "dominantes) e testa cada uma: tem de ser quadrada, ter tamanho plausível e conter marcas "
               "legíveis, inteiras e centradas. A sombra falha aqui porque não tem marcas. "
               "Entre hipóteses sobrepostas, fica a mais quadrada e maior.")
    c1, c2 = st.columns([3, 2])
    with c1:
        mostrar(e["hipoteses_img"])
        st.markdown("🔲 cinza: rejeitada &nbsp;·&nbsp; 🟨 amarelo: aceita &nbsp;·&nbsp; 🟩 verde: escolhida")
    with c2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Avaliadas", e["n_avaliadas"])
        m2.metric("Aceitas", e["n_aceitas_antes"])
        m3.metric("Dados", e["n_finais"])
        motivos = {k: v for k, v in e["motivos"].items() if k != "aceita"}
        if motivos:
            st.caption("Por que as hipóteses foram rejeitadas")
            st.bar_chart(pd.Series(motivos).sort_values(), horizontal=True)


def _aba_dados(res):
    if not res.dados:
        st.info("Nenhum dado foi validado.")
        return
    st.caption("Cada dado é endireitado (transformação de perspectiva). As marcas são os pixels de cor "
               "diferente do corpo do dado. Pontos são contados; algarismos passam por regras sobre "
               "buracos, hastes e a tinta em cada quadrante.")
    for i, d in enumerate(res.dados, 1):
        with st.container(border=True):
            c1, c2, c3 = st.columns([2, 2, 3])
            with c1:
                mostrar(d.face, f"Dado {i} endireitado")
            with c2:
                mostrar(d.face_anotada, "O que foi detectado")
            with c3:
                st.markdown(f"### {d.valor}")
                st.caption(f"Dado {i} · {d.tipo}")
                for linha in d.explicacao:
                    st.markdown(f"- {linha}")
                if d.caract:
                    c = d.caract
                    with st.expander("Medidas usadas nas regras"):
                        medidas = pd.DataFrame([
                            ("Buracos fechados", len(c["buracos"])),
                            ("Tinta canto sup. esquerdo (TL)", round(c["TL"], 2)),
                            ("Tinta canto sup. direito (TR)", round(c["TR"], 2)),
                            ("Tinta canto inf. esquerdo (BL)", round(c["BL"], 2)),
                            ("Tinta canto inf. direito (BR)", round(c["BR"], 2)),
                            ("Barra no topo", round(c["topo"], 2)),
                            ("Barra no meio", round(c["meio"], 2)),
                            ("Barra na base", round(c["base"], 2)),
                            ("Haste vertical", round(c["haste"], 2)),
                        ], columns=["Medida", "Valor"])
                        st.dataframe(medidas, hide_index=True)


def _aba_soma(res):
    e = res.etapas
    if res.dados:
        expr = " + ".join(str(d.valor) for d in res.dados)
        st.markdown(f"## {expr} = {res.soma}" if len(res.dados) > 1 else f"## {res.soma}")
    st.caption("Tempo gasto em cada etapa (em segundos)")
    tempos = pd.Series({k: round(v, 3) for k, v in e["tempos"].items()})
    st.bar_chart(tempos, horizontal=True)
    st.caption(f"Tempo total: {e['tempo_total']:.2f} s")

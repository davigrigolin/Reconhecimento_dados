"""Interface Streamlit: envie uma foto (ou use a câmera) e veja os valores e a soma.

Executar:  streamlit run app.py
"""
import cv2
import numpy as np
import streamlit as st

from dados_core import processar
from interface import mostrar_resultado

st.set_page_config(page_title="Reconhecimento de Dados", layout="wide")
st.title("🎲 Reconhecimento automático de dados")
st.caption("OpenCV e regras geométricas — sem IA ou modelos treinados. Reconhece pontos, algarismos e as faces centrais dos dados poliédricos testados (D4, D8, D12 e D20).")
st.caption("Envie uma foto com boa iluminação, mantendo os dados inteiros e os números voltados para a câmera.")

origem = st.radio("Entrada da imagem", ["Enviar arquivo", "Câmera"], horizontal=True)
arq = (st.file_uploader("Foto dos dados", type=["jpg", "jpeg", "png"])
       if origem == "Enviar arquivo" else st.camera_input("Tire a foto"))

if arq is not None:
    img = cv2.imdecode(np.frombuffer(arq.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Não consegui abrir essa imagem. Tente outro arquivo.")
    else:
        with st.spinner("Processando..."):
            res = processar(img, detalhado=True)
        mostrar_etapas = st.toggle("Mostrar etapas do pipeline", value=True)
        mostrar_resultado(res, mostrar_etapas)

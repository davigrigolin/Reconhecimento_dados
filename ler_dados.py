"""Uso em linha de comando:  python ler_dados.py foto.jpg [saida.jpg]"""
import sys
import cv2
from dados_core import processar

img = cv2.imread(sys.argv[1])
if img is None:
    sys.exit(f"Não foi possível abrir {sys.argv[1]}")
res = processar(img)
for i, d in enumerate(res.dados, 1):
    print(f"Dado {i}: {d.valor if d.valor else '?'}  ({d.tipo})")
print(f"Soma: {res.soma}")
cv2.imwrite(sys.argv[2] if len(sys.argv) > 2 else "resultado.jpg", res.imagem_anotada)

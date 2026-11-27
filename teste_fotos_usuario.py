"""Regressão das cinco fotos fornecidas para a melhoria do reconhecimento."""
from pathlib import Path
import cv2
from dados_core import processar

BASE = Path(__file__).resolve().parent
CASOS = [
    (BASE / "fotos_usuario" / "cena_seis_dados.png", [6, 5, 3, 2, 4, 1]),
    (BASE / "fotos_usuario" / "d20_15.jpeg", [15]),
    (BASE / "fotos_usuario" / "d12_11.jpeg", [11]),
    (BASE / "fotos_usuario" / "d8_8.jpeg", [8]),
    (BASE / "fotos_usuario" / "d4_4.jpeg", [4]),
]


def main():
    total = 0
    aprovados = 0
    for arquivo, esperado in CASOS:
        imagem = cv2.imread(str(arquivo))
        if imagem is None:
            print(f"ERRO: não foi possível abrir {arquivo.name}")
            total += 1
            continue
        resultado = processar(imagem)
        obtido = [d.valor for d in resultado.dados]
        ok = obtido == esperado
        total += 1
        aprovados += int(ok)
        status = "OK" if ok else "FALHOU"
        print(f"{status}: {arquivo.name}: esperado={esperado}, obtido={obtido}, soma={resultado.soma}")
        # Salva a imagem anotada ao lado do projeto para inspeção visual.
        destino = BASE / "resultados_fotos_usuario" / f"{arquivo.stem}_resultado.png"
        destino.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(destino), resultado.imagem_anotada)
    print(f"\nResultado: {aprovados}/{total} casos corretos")
    return 0 if aprovados == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Teste de estresse: cenas sintéticas com 2 a 6 dados misturados em vários fundos."""
import random
import numpy as np
import cv2
import teste_sintetico as ts
import dados_core as dc

def cena_aleatoria(rng):
    n = rng.randint(2, 6)
    ds, vals, angs = [], [], []
    for _ in range(n):
        v = rng.randint(1, 6)
        modo = rng.choice(['pontos', 'algarismo'])
        cor = rng.choice(['branco', 'vermelho'])
        fonte = rng.choice(ts.FONTES) if modo == 'algarismo' else None
        ds.append(ts.dado(v, modo, cor, fonte=fonte)); vals.append(v)
        angs.append(rng.choice([0, 0, 6, -8, 12, -15, 20]))
    return ts.cena(ds, angs), vals

def main(N=40, seed=3, fundos=('verde', 'madeira', 'cinza')):
    rng = random.Random(seed)
    ok = 0; falhas = []
    for i in range(N):
        ts.FUNDO_ATUAL = rng.choice(fundos)
        img, vals = cena_aleatoria(rng)
        r = dc.processar(img)
        got = [d.valor for d in r.dados]
        if sorted(got) == sorted(vals):
            ok += 1
        else:
            falhas.append((i, ts.FUNDO_ATUAL, sorted(vals), sorted(got)))
    print(f"cenas corretas: {ok}/{N}")
    for f in falhas[:12]:
        print("  FALHA", f)

if __name__ == '__main__':
    main()

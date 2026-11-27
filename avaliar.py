"""
Avaliação quantitativa do reconhecimento de dados.

Duas formas de uso:

  1) Com fotos reais e um gabarito (CSV):
       python avaliar.py --pasta fotos --gabarito fotos/gabarito.csv

  2) Com cenas sintéticas geradas automaticamente (não precisa de fotos):
       python avaliar.py --sintetico 60 --semente 1

O gabarito é um CSV com, no mínimo, as colunas:
    arquivo   nome do arquivo de imagem (dentro da pasta)
    valores   valores dos dados em ordem de leitura (esquerda->direita, cima->baixo),
              separados por ";"   ex.: 6;3
Qualquer outra coluna (fundo, luz, angulo, ...) vira uma "condição": o relatório
mostra o desempenho separado por cada valor dessas colunas. A coluna opcional
"observacao" é ignorada.

Saídas (pasta --saida, padrão "resultados"):
    relatorio.md            texto pronto para colar no relatório do projeto
    detalhe_por_imagem.csv  esperado x obtido de cada imagem
    matriz_confusao.csv     matriz de confusão (linhas = esperado, colunas = obtido)
"""
import argparse
import csv
import os
import random
import time
from collections import Counter, defaultdict

import cv2

from dados_core import processar

AUSENTE = "ausente"      # havia um dado, o sistema não detectou
EXTRA = "extra"          # o sistema detectou um dado que não existe
IGNORAR = {"arquivo", "valores", "observacao"}


# --------------------------------------------------------------------------
# Casamento entre valores esperados e obtidos
# --------------------------------------------------------------------------
def casar(esperado, obtido):
    """
    Devolve lista de pares (esperado, obtido). Se a quantidade bate, pareia por
    ordem de leitura. Se não bate, pareia primeiro os valores iguais; o que
    sobra do esperado vira (valor, AUSENTE) e o que sobra do obtido vira
    (EXTRA, valor).
    """
    if len(esperado) == len(obtido):
        return list(zip(esperado, obtido))
    restante = list(obtido)
    pares, faltou = [], []
    for e in esperado:
        if e in restante:
            restante.remove(e)
            pares.append((e, e))
        else:
            faltou.append(e)
    pares += [(e, AUSENTE) for e in faltou]
    pares += [(EXTRA, o) for o in restante]
    return pares


# --------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------
def avaliar_imagem(img, esperado):
    t = time.time()
    r = processar(img)
    obtido = [d.valor for d in r.dados]
    return obtido, time.time() - t


def registros_de_fotos(pasta, gabarito):
    regs = []
    with open(gabarito, newline="", encoding="utf-8") as f:
        for lin in csv.DictReader(f):
            esperado = [int(v) for v in lin["valores"].replace(",", ";").split(";") if v.strip()]
            img = cv2.imread(os.path.join(pasta, lin["arquivo"]))
            if img is None:
                print(f"AVISO: não consegui abrir {lin['arquivo']}")
                continue
            obtido, dt = avaliar_imagem(img, esperado)
            cond = {k: v for k, v in lin.items() if k not in IGNORAR and v}
            regs.append(dict(nome=lin["arquivo"], esperado=esperado, obtido=obtido,
                             cond=cond, tempo=dt))
            print(f"  {lin['arquivo']:<22} esperado={esperado} obtido={obtido}")
    return regs


def registros_sinteticos(n, semente):
    """Cenas aleatórias (2 a 6 dados) em fundos variados. Exige teste_sintetico.py."""
    import teste_cenas as tc
    import teste_sintetico as ts
    rng = random.Random(semente)
    regs = []
    for i in range(n):
        ts.FUNDO_ATUAL = rng.choice(("verde", "madeira", "cinza"))
        img, vals = tc.cena_aleatoria(rng)
        obtido, dt = avaliar_imagem(img, vals)
        regs.append(dict(nome=f"cena_{i:03d}", esperado=vals, obtido=obtido,
                         cond={"fundo": ts.FUNDO_ATUAL, "n_dados": str(len(vals))}, tempo=dt))
    return regs


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------
def metricas(regs):
    """Métricas agregadas de uma lista de registros."""
    n_esp = n_obt = n_ok = 0
    fotos_ok = soma_ok = 0
    erro_soma = 0
    for r in regs:
        pares = casar(r["esperado"], r["obtido"])
        n_esp += len(r["esperado"])
        n_obt += len(r["obtido"])
        n_ok += sum(1 for e, o in pares if e == o and e not in (AUSENTE, EXTRA))
        fotos_ok += r["esperado"] == r["obtido"]
        soma_ok += sum(r["esperado"]) == sum(r["obtido"])
        erro_soma += abs(sum(r["esperado"]) - sum(r["obtido"]))
    n = max(1, len(regs))
    return dict(
        imagens=len(regs), dados_esperados=n_esp, dados_detectados=n_obt, dados_corretos=n_ok,
        recall=n_ok / max(1, n_esp), precisao=n_ok / max(1, n_obt),
        imagens_perfeitas=fotos_ok / n, soma_correta=soma_ok / n, erro_medio_soma=erro_soma / n,
        tempo_medio=sum(r["tempo"] for r in regs) / n)


def matriz_confusao(regs):
    cont = Counter()
    for r in regs:
        for e, o in casar(r["esperado"], r["obtido"]):
            cont[(e, o)] += 1
    valores = sorted({v for (e, o) in cont for v in (e, o) if isinstance(v, int)})
    linhas = valores + [EXTRA]
    colunas = valores + [AUSENTE]
    return linhas, colunas, cont


def por_condicao(regs):
    grupos = defaultdict(list)
    for r in regs:
        for k, v in r["cond"].items():
            grupos[(k, v)].append(r)
    return {chave: metricas(rs) for chave, rs in sorted(grupos.items())}


# --------------------------------------------------------------------------
# Saída
# --------------------------------------------------------------------------
def pct(x):
    return f"{100 * x:.1f}%"


def texto_matriz(linhas, colunas, cont):
    larg = 9
    cab = "esperado\\obtido".ljust(16) + "".join(str(c).rjust(larg) for c in colunas)
    out = [cab]
    for e in linhas:
        out.append(str(e).ljust(16) + "".join(
            str(cont.get((e, o), 0) if not (e == EXTRA and o == AUSENTE) else "-").rjust(larg)
            for o in colunas))
    return "\n".join(out)


def gerar_relatorio(regs, saida):
    os.makedirs(saida, exist_ok=True)
    m = metricas(regs)
    linhas, colunas, cont = matriz_confusao(regs)
    cond = por_condicao(regs)

    md = ["# Avaliação do sistema de reconhecimento de dados", ""]
    md += ["## Resultado geral", "",
           "| Métrica | Valor |", "|---|---|",
           f"| Imagens avaliadas | {m['imagens']} |",
           f"| Dados esperados / detectados | {m['dados_esperados']} / {m['dados_detectados']} |",
           f"| Dados lidos corretamente | {m['dados_corretos']} |",
           f"| Recall (dados achados e lidos certo / existentes) | {pct(m['recall'])} |",
           f"| Precisão (lidos certo / detectados) | {pct(m['precisao'])} |",
           f"| Imagens 100% corretas | {pct(m['imagens_perfeitas'])} |",
           f"| Soma final correta | {pct(m['soma_correta'])} |",
           f"| Erro médio absoluto da soma | {m['erro_medio_soma']:.2f} |",
           f"| Tempo médio por imagem | {m['tempo_medio']:.2f} s |", ""]

    if cond:
        md += ["## Desempenho por condição", "",
               "| Condição | Valor | Imagens | Recall | Precisão | Imagens 100% corretas |",
               "|---|---|---|---|---|---|"]
        for (k, v), mm in cond.items():
            md.append(f"| {k} | {v} | {mm['imagens']} | {pct(mm['recall'])} | "
                      f"{pct(mm['precisao'])} | {pct(mm['imagens_perfeitas'])} |")
        md.append("")

    md += ["## Matriz de confusão", "",
           "Linhas = valor esperado; colunas = valor obtido. `ausente` = dado que existia e "
           "não foi detectado; `extra` = dado detectado que não existe.", "",
           "```", texto_matriz(linhas, colunas, cont), "```", ""]

    erros = [r for r in regs if r["esperado"] != r["obtido"]]
    md += [f"## Imagens com erro ({len(erros)})", ""]
    if erros:
        md += ["| Imagem | Esperado | Obtido |", "|---|---|---|"]
        md += [f"| {r['nome']} | {r['esperado']} | {r['obtido']} |" for r in erros]
    else:
        md.append("Nenhuma.")
    open(os.path.join(saida, "relatorio.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")

    with open(os.path.join(saida, "detalhe_por_imagem.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imagem", "esperado", "obtido", "soma_esperada", "soma_obtida", "ok", "tempo_s"])
        for r in regs:
            w.writerow([r["nome"], ";".join(map(str, r["esperado"])), ";".join(map(str, r["obtido"])),
                        sum(r["esperado"]), sum(r["obtido"]), r["esperado"] == r["obtido"],
                        f"{r['tempo']:.2f}"])
    with open(os.path.join(saida, "matriz_confusao.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["esperado\\obtido"] + colunas)
        for e in linhas:
            w.writerow([e] + [("" if (e == EXTRA and o == AUSENTE) else cont.get((e, o), 0))
                              for o in colunas])
    return m, linhas, colunas, cont, cond


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pasta", help="pasta com as imagens")
    ap.add_argument("--gabarito", help="CSV com arquivo,valores[,condições...]")
    ap.add_argument("--sintetico", type=int, metavar="N", help="avalia N cenas sintéticas")
    ap.add_argument("--semente", type=int, default=1)
    ap.add_argument("--saida", default="resultados")
    a = ap.parse_args()

    if a.sintetico:
        print(f"Gerando e avaliando {a.sintetico} cenas sintéticas...")
        regs = registros_sinteticos(a.sintetico, a.semente)
    elif a.pasta and a.gabarito:
        print("Avaliando fotos...")
        regs = registros_de_fotos(a.pasta, a.gabarito)
    else:
        ap.error("use --pasta e --gabarito, ou --sintetico N")

    m, linhas, colunas, cont, cond = gerar_relatorio(regs, a.saida)
    print("\n=== RESULTADO GERAL ===")
    print(f"imagens: {m['imagens']}   dados esperados: {m['dados_esperados']}   "
          f"detectados: {m['dados_detectados']}   corretos: {m['dados_corretos']}")
    print(f"recall {pct(m['recall'])} | precisão {pct(m['precisao'])} | "
          f"imagens 100% corretas {pct(m['imagens_perfeitas'])} | soma correta {pct(m['soma_correta'])} | "
          f"{m['tempo_medio']:.2f} s/imagem")
    if cond:
        print("\n=== POR CONDIÇÃO ===")
        for (k, v), mm in cond.items():
            print(f"  {k}={v:<14} imagens={mm['imagens']:<3} recall={pct(mm['recall']):<7} "
                  f"precisão={pct(mm['precisao']):<7} perfeitas={pct(mm['imagens_perfeitas'])}")
    print("\n=== MATRIZ DE CONFUSÃO ===")
    print(texto_matriz(linhas, colunas, cont))
    print(f"\nArquivos gravados em: {a.saida}/")


if __name__ == "__main__":
    main()

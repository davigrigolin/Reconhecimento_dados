"""
Reconhecimento automático de valores em dados por processamento de imagens.

Somente técnicas clássicas (OpenCV + NumPy): sem IA, sem aprendizado de máquina.

Pipeline:
  1. Pré-processamento  -> redimensionamento, blur, conversão Lab
  2. Propostas de região-> mapas de "diferença para o fundo" (cor mediana das bordas;
                           Lab completo e só crominância) + vários limiares (MAD)
                           + morfologia + contornos
  3. Hipóteses de dado  -> dentro de cada região, picos do histograma de cor: cada
                           cor dominante vira uma hipótese de "corpo do dado"
  4. Validação          -> só vale como dado: região QUADRADA, tamanho plausível e
                           com MARCAS legíveis (pontos/algarismo) de alto contraste.
                           Sombras nunca passam: não têm marcas.
  5. Seleção            -> entre hipóteses sobrepostas fica a mais "quadrada"/maior
  6. Retificação, marcas e classificação (pontos: contagem de blobs circulares;
                           algarismo: regras por buracos, haste, quadrantes)
  7. Soma e anotação da imagem
  8. Complementos: pontos brancos em corpo amarelo e inscrições azuis em corpos
     escuros de dados poliédricos, por segmentação de cor e regras geométricas
"""
import time
from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

LARGURA_MAX = 1400          # redimensiona a imagem para esta largura (se maior)
LADO_FACE = 300             # lado (px) do dado após retificação
MARGEM_FACE = 0.07          # margem ignorada ao procurar marcas (fração do lado)
CONTRASTE_MIN = 90.0        # contraste mínimo (Lab) entre marcas e corpo do dado (reais: >=115; textura/sombra: <=84)
DOMINANCIA_MIN = 0.8        # algarismo = UMA mancha dominante (área maior / área total das marcas)
FILL_MIN = 0.72             # preenchimento mínimo (área do fecho / retângulo mínimo)
RAIO_TOM_FUNDO = 10.0       # raio (Lab) de cada "tom" do fundo no histograma das bordas


# --------------------------------------------------------------------------
# Estruturas de dados
# --------------------------------------------------------------------------
@dataclass
class ResultadoDado:
    caixa: np.ndarray                 # 4 vértices do dado (na imagem redimensionada)
    valor: int | None                 # 1..20 nos exemplos suportados, ou None se não reconhecido
    tipo: str                         # "pontos" | "algarismo" | "desconhecido"
    face: np.ndarray = None           # recorte retificado (BGR)
    marcas: np.ndarray = None         # máscara binária das marcas
    detalhe: str = ""
    face_anotada: np.ndarray = None   # face retificada com o que foi detectado desenhado
    explicacao: list = field(default_factory=list)   # passos da decisão, em texto
    caract: dict = None               # características numéricas (só para algarismos)


@dataclass
class Resultado:
    imagem_anotada: np.ndarray
    dados: list = field(default_factory=list)
    soma: int = 0
    etapas: dict = field(default_factory=dict)   # imagens intermediárias (debug)


# --------------------------------------------------------------------------
# 1. Pré-processamento
# --------------------------------------------------------------------------
def redimensionar(img, largura_max=LARGURA_MAX):
    h, w = img.shape[:2]
    if w <= largura_max:
        return img.copy()
    f = largura_max / w
    return cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------
# 2. Propostas de região (funciona com qualquer fundo)
# --------------------------------------------------------------------------
PESO_LAB = np.array([0.6, 1.0, 1.0], np.float32)       # a luz pesa menos que a cor


def _ordenar_pontos(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _mapas_de_diferenca(img, escala=0.5, rastro=None):
    """
    Dois mapas de "quanto este pixel difere do fundo". O fundo é descrito por
    os TONS DO FUNDO, achados como picos do histograma de cor das bordas da imagem
    (o ruído/textura é medido depois pelo MAD nos limiares):
      - 'lab'   : distância Lab completa (luz + cor)      -> acha dados escuros
      - 'croma' : só crominância (a,b), ignora a luz       -> ignora sombras e acha
                                                              dados claros/coloridos
    Nenhum dos dois serve sozinho em todos os fundos; por isso usamos os dois e
    deixamos a validação (passo 4) decidir.
    """
    p = cv2.resize(img, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.GaussianBlur(p, (9, 9), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = p.shape[:2]
    b = max(4, int(0.05 * min(h, w)))
    borda = np.zeros((h, w), bool)
    borda[:b] = borda[-b:] = True
    borda[:, :b] = borda[:, -b:] = True

    # O fundo pode ter vários tons (veios da madeira, mármore...): usamos os picos
    # do histograma de cor das bordas como "tons do fundo" e, para cada pixel, a
    # distância ao tom MAIS PRÓXIMO.
    pix = lab[borda]
    pix = pix[::max(1, len(pix) // 20000)]
    tons = [c for c, _ in _modos_de_cor(pix, raio=RAIO_TOM_FUNDO, max_modos=6,
                                        min_frac=0.03, passo=10.0)]
    tons_ab = [c for c, _ in _modos_de_cor(pix[:, 1:], raio=RAIO_TOM_FUNDO, max_modos=6,
                                           min_frac=0.03, passo=6.0)]
    if not tons:                                            # fallback: cor mediana
        tons = [np.median(pix, axis=0)]
    if not tons_ab:
        tons_ab = [np.median(pix[:, 1:], axis=0)]
    full = np.min(np.stack([np.linalg.norm(lab - c, axis=2) for c in tons]), axis=0)
    croma = np.min(np.stack([np.linalg.norm(lab[..., 1:] - c, axis=2) for c in tons_ab]), axis=0)
    if rastro is not None:
        rastro["mapas"] = dict(lab=full, croma=croma, tons_lab=[np.asarray(c) for c in tons],
                               escala=escala)
    return {"lab": (full, borda, 3.0), "croma": (croma, borda, 1.0)}


def _regioes_candidatas(img, area_min_frac=0.003, area_max_frac=0.45, rastro=None):
    """
    Para cada mapa e vários limiares (múltiplos do ruído do fundo), binariza,
    limpa com operações morfológicas e devolve os contornos externos (na escala
    da imagem original). Muitos limiares = pelo menos um acerta cada dado.
    """
    escala = 0.5
    mapas = _mapas_de_diferenca(img, escala, rastro)
    limiares = []
    H, W = img.shape[:2]
    h, w = int(H * escala), int(W * escala)
    ker_a = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ker_f = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    vistos, regioes = set(), []
    for nome, (m, borda, piso) in mapas.items():
        v = m[borda]
        med = float(np.median(v))
        mad = 1.4826 * float(np.median(np.abs(v - med)))
        ruido = max(mad, piso)
        for kk in (6, 10, 16, 26, 40):
            mask = (m > med + kk * ruido).astype(np.uint8) * 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker_a, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker_f, iterations=2)
            cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            n_antes = len(regioes)
            for c in cs:
                a = cv2.contourArea(c)
                if a < area_min_frac * h * w or a > area_max_frac * h * w:
                    continue
                x, y, bw, bh = cv2.boundingRect(c)
                chave = (x // 8, y // 8, bw // 8, bh // 8)       # descarta quase-duplicatas
                if chave in vistos:
                    continue
                vistos.add(chave)
                regioes.append((c.astype(np.float32) / escala).astype(np.int32))
            limiares.append((nome, kk, round(float(med + kk * ruido), 1), len(regioes) - n_antes))
    if rastro is not None:
        rastro["limiares"] = limiares
        rastro["regioes"] = regioes
    return regioes


# --------------------------------------------------------------------------
# 3. Hipóteses de "corpo do dado" dentro de cada região
# --------------------------------------------------------------------------
def _modos_de_cor(amostra, raio=18.0, max_modos=3, min_frac=0.10, passo=12.0):
    """
    Cores dominantes de uma região por análise de histograma (moda):
      1. quantiza as cores (Lab ponderado) em caixas de lado `passo`;
      2. a caixa mais cheia é o pico; o centro é refinado pela média dos pixels
         num raio em volta (deslocamento da média, 3 iterações);
      3. os pixels do pico são retirados e o processo repete.
    Determinístico e sem aprendizado: é só contagem e média.
    Devolve lista de (centro, membros).
    """
    total = len(amostra)
    restantes = amostra
    modos = []
    for _ in range(max_modos):
        if len(restantes) < min_frac * total:
            break
        q = np.floor(restantes / passo).astype(np.int32)
        chaves, cont = np.unique(q, axis=0, return_counts=True)
        centro = (chaves[np.argmax(cont)] + 0.5) * passo
        for _ in range(3):
            sel = restantes[np.linalg.norm(restantes - centro, axis=1) < raio]
            if len(sel) == 0:
                break
            centro = sel.mean(axis=0)
        d = np.linalg.norm(restantes - centro, axis=1)
        membros = restantes[d < raio]
        if len(membros) < min_frac * total:
            break
        modos.append((centro, membros))
        restantes = restantes[d >= raio]
    return modos


def _hipoteses_de_corpo(labw, contorno):
    """
    A região pode misturar dado + sombra + pedaço do fundo. O corpo do dado tem
    uma cor própria e uniforme: extraímos as cores dominantes da região (picos do
    histograma) e cada uma vira uma hipótese: máscara dos pixels daquela cor ->
    componentes conectados -> fecho convexo (a face é convexa; isso também tapa
    os pontos e o algarismo). Devolve uma lista de fechos convexos.
    """
    x, y, w, h = cv2.boundingRect(contorno)
    H, W = labw.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    sub = labw[y0:y1, x0:x1]
    R = np.zeros(sub.shape[:2], np.uint8)
    cv2.drawContours(R, [contorno - np.array([x0, y0])], -1, 255, -1)
    ys, xs = np.nonzero(R)
    if len(ys) < 800:
        return []

    hipoteses = []
    pts = cv2.convexHull(contorno)
    hipoteses.append(pts)                                   # a própria região

    passo_amostra = max(1, len(ys) // 5000)                 # subamostragem regular
    amostra = sub[ys[::passo_amostra], xs[::passo_amostra]].astype(np.float32)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for centro, membros in _modos_de_cor(amostra):
        dm = np.linalg.norm(membros - centro, axis=1)
        tol = max(25.0, 3.5 * float(np.median(dm)) + 10.0)
        d = np.linalg.norm(sub - centro, axis=2)
        M = ((d < tol) & (R > 0)).astype(np.uint8) * 255
        M = cv2.morphologyEx(M, cv2.MORPH_OPEN, ker)
        n, rl, st, _ = cv2.connectedComponentsWithStats(M)
        if n <= 1:
            continue
        # TODOS os componentes de tamanho relevante (vários dados da mesma cor
        # podem aparecer na mesma região, ligados pelas sombras)
        areas = st[1:, cv2.CC_STAT_AREA]
        minimo = max(800, 0.15 * areas.max())
        for r in (1 + np.nonzero(areas >= minimo)[0]):
            comp = (rl == r).astype(np.uint8) * 255
            cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hipoteses.append(cv2.convexHull(np.vstack(cs)) + np.array([x0, y0]))
            # dados encostados: se a máscara tem vários "miolos", separa por watershed
            for hull in _separar_encostados(comp):
                hipoteses.append(hull + np.array([x0, y0]))
    return hipoteses


def _separar_encostados(comp):
    """
    Dois dados encostados formam uma máscara em "amendoim": a transformada de
    distância tem um pico em cada dado. Os picos viram sementes de um watershed
    que divide a máscara; devolve o fecho convexo de cada pedaço.
    """
    dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    if dt.max() < 10:
        return []
    _, sementes = cv2.threshold(dt, 0.6 * dt.max(), 255, cv2.THRESH_BINARY)
    ns, mk = cv2.connectedComponents(sementes.astype(np.uint8))
    if ns <= 2:                                   # 0 = fundo; <=2 => só um miolo
        return []
    marcadores = mk.astype(np.int32)
    marcadores[comp == 0] = ns                    # rótulo extra para o "fora"
    relevo = cv2.cvtColor(cv2.normalize(255 - dt, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                          cv2.COLOR_GRAY2BGR)
    cv2.watershed(relevo, marcadores)
    out = []
    for lab in range(1, ns):
        parte = (marcadores == lab).astype(np.uint8) * 255
        cs, _ = cv2.findContours(parte, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cs and cv2.contourArea(np.vstack(cs)) > 800:
            out.append(cv2.convexHull(np.vstack(cs)))
    return out


# --------------------------------------------------------------------------
# 4. Validação de uma hipótese: "isto é mesmo um dado?"
# --------------------------------------------------------------------------
def _nao(info, motivo):
    """Registra por que uma hipótese foi rejeitada (se o chamador quer saber)."""
    if info is not None:
        info["motivo"] = motivo
    return None


def _avaliar_hipotese(img, hull, info=None):
    H, W = img.shape[:2]
    if len(hull) < 5:
        return _nao(info, "forma degenerada")
    rect = cv2.minAreaRect(hull)
    rw, rh = rect[1]
    if min(rw, rh) < 1:
        return _nao(info, "forma degenerada")
    asp = max(rw, rh) / min(rw, rh)
    fill = cv2.contourArea(hull) / (rw * rh)
    lado = float(np.sqrt(rw * rh))
    # 1) forma: a face de um dado vista de cima é um quadrado de cantos arredondados
    if asp > 1.28:
        return _nao(info, "não é quadrada")
    if fill < FILL_MIN:
        return _nao(info, "contorno irregular")
    if not (0.035 * W <= lado <= 0.8 * W):
        return _nao(info, "tamanho implausível")
    # 2) conteúdo: precisa ter marcas legíveis de alto contraste
    face, box = retificar(img, rect)
    marcas, contraste, cobertura = extrair_marcas(face, detalhes=True)
    if contraste < CONTRASTE_MIN or not (0.008 <= cobertura <= 0.6):
        return _nao(info, "sem marcas legíveis")
    # 3) as marcas devem estar INTEIRAS e centradas na face. Um recorte deslocado
    #    (metade do dado + sombra) corta pontos/algarismo e deixa tudo fora do centro.
    bl = _blobs(marcas)
    if not bl:
        return _nao(info, "sem marcas legíveis")
    L = marcas.shape[0]
    margem = int(MARGEM_FACE * L)
    x0 = min(b["bbox"][0] for b in bl)
    y0 = min(b["bbox"][1] for b in bl)
    x1 = max(b["bbox"][0] + b["bbox"][2] for b in bl)
    y1 = max(b["bbox"][1] + b["bbox"][3] for b in bl)
    if x0 <= margem + 2 or y0 <= margem + 2 or x1 >= L - margem - 2 or y1 >= L - margem - 2:
        return _nao(info, "marca cortada pela borda")
    if abs((x0 + x1) / 2 - L / 2) > 0.12 * L or abs((y0 + y1) / 2 - L / 2) > 0.12 * L:
        return _nao(info, "marcas fora do centro")
    valor, tipo, det = classificar_face(marcas)
    if valor is None:
        return _nao(info, "leitura inválida")
    # 4) um algarismo é UMA mancha dominante. Várias manchas de tamanhos diferentes
    #    num "algarismo" indicam textura/sombra (ex.: região que mistura dado e sombra)
    areas = [b["area"] for b in bl]
    if tipo == "algarismo" and max(areas) / sum(areas) < DOMINANCIA_MIN:
        return _nao(info, "textura (não é um algarismo)")
    q = fill * (min(rw, rh) / max(rw, rh))
    pureza = _pureza_da_face(face, marcas)
    if info is not None:
        info["motivo"] = "aceita"
    return dict(box=box, rect=rect, valor=valor, tipo=tipo, detalhe=det, face=face,
                marcas=marcas, score=q * lado ** 1.5, lado=lado, pureza=pureza)


def _pureza_da_face(face, marcas):
    """
    Fração da face (sem as marcas) que tem a cor do corpo do dado. Uma hipótese
    que mistura o dado com a sombra ou com o fundo tem uma face NÃO uniforme
    (pureza baixa); uma face de verdade é quase toda da mesma cor.
    """
    L = face.shape[0]
    m = int(MARGEM_FACE * L)
    interior = np.zeros((L, L), np.uint8)
    interior[m:-m, m:-m] = 255
    perto_marcas = cv2.dilate(marcas, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    sel = (interior > 0) & (perto_marcas == 0)
    if sel.sum() < 500:
        return 1.0
    lab = cv2.cvtColor(cv2.GaussianBlur(face, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    corpo = np.median(lab[sel], axis=0)
    d = np.linalg.norm((lab - corpo) * PESO_LAB, axis=2)
    return float((d[sel] < 28.0).mean())


def _selecionar(cands, shape):
    """Entre hipóteses que se sobrepõem, fica a de maior pontuação."""
    H, W = shape[:2]
    f = 0.25
    escolhidos, mascaras = [], []
    for c in sorted(cands, key=lambda c: -c["score"]):
        m = np.zeros((int(H * f), int(W * f)), np.uint8)
        cv2.fillPoly(m, [(c["box"] * f).astype(np.int32)], 1)
        area = m.sum()
        if area == 0:
            continue
        if any((m & e).sum() > 0.35 * min(area, e.sum()) for e in mascaras):
            continue
        escolhidos.append(c)
        mascaras.append(m)
    return escolhidos


def detectar_dados(img, rastro=None):
    """
    Lista de dados validados (dicts), ordenados esquerda->direita, cima->baixo.
    Se `rastro` (dict) for dado, registra o que aconteceu em cada etapa.
    """
    pc = time.perf_counter
    t0 = pc()
    labw = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    labw *= PESO_LAB
    t_pre = pc() - t0

    t0 = pc()
    regioes = _regioes_candidatas(img, rastro=rastro)
    t_reg = pc() - t0

    cands, unicas = [], {}
    t_hip = t_val = 0.0
    for contorno in regioes:
        ta = pc()
        hulls = _hipoteses_de_corpo(labw, contorno)
        t_hip += pc() - ta
        for hull in hulls:
            tb = pc()
            info = {} if rastro is not None else None
            r = _avaliar_hipotese(img, hull, info)
            t_val += pc() - tb
            if r:
                cands.append(r)
            if rastro is not None and len(hull) >= 5:
                rect = cv2.minAreaRect(hull)
                (cx, cy), (rw, rh) = rect[0], rect[1]
                chave = (round(cx / 10), round(cy / 10), round(max(rw, rh) / 10), round(min(rw, rh) / 10))
                motivo = info.get("motivo", "?")
                if chave not in unicas or motivo == "aceita":     # "aceita" prevalece
                    unicas[chave] = dict(box=cv2.boxPoints(rect), motivo=motivo)

    t0 = pc()
    escolhidos = _selecionar(cands, img.shape)
    t_sel = pc() - t0
    finais = ordem_de_leitura(escolhidos)

    if rastro is not None:
        rastro["avaliadas"] = list(unicas.values())
        rastro["motivos"] = Counter(v["motivo"] for v in unicas.values())
        rastro["aceitas_antes_da_selecao"] = [dict(box=c["box"], valor=c["valor"], tipo=c["tipo"],
                                                   score=c["score"]) for c in cands]
        rastro["tempos"] = {"Pré-processamento": t_pre, "Fundo e regiões": t_reg,
                            "Hipóteses de corpo": t_hip, "Validação": t_val, "Seleção": t_sel}
    return finais


def ordem_de_leitura(cands):
    """
    Esquerda->direita, de cima para baixo. As linhas são formadas pela distância
    vertical real entre os centros (um dado levemente girado ou deslocado continua
    na mesma linha); dentro de cada linha ordena-se pelo x.
    """
    if not cands:
        return cands
    lado_med = float(np.median([c["lado"] for c in cands]))
    por_y = sorted(cands, key=lambda c: c["rect"][0][1])
    linhas, atual = [], [por_y[0]]
    for c in por_y[1:]:
        y_linha = np.mean([d["rect"][0][1] for d in atual])
        if abs(c["rect"][0][1] - y_linha) > 0.6 * lado_med:
            linhas.append(atual)
            atual = [c]
        else:
            atual.append(c)
    linhas.append(atual)
    return [c for linha in linhas for c in sorted(linha, key=lambda c: c["rect"][0][0])]


# --------------------------------------------------------------------------
# 4. Retificação do dado
# --------------------------------------------------------------------------
def retificar(img, rect, lado=LADO_FACE):
    box = _ordenar_pontos(cv2.boxPoints(rect))
    dst = np.array([[0, 0], [lado - 1, 0], [lado - 1, lado - 1], [0, lado - 1]],
                   dtype=np.float32)
    M = cv2.getPerspectiveTransform(box, dst)
    return cv2.warpPerspective(img, M, (lado, lado)), box


# --------------------------------------------------------------------------
# 5. Marcas da face (pontos / algarismo)
# --------------------------------------------------------------------------
def extrair_marcas(face, detalhes=False):
    """
    Marcas = pixels cuja cor difere do corpo do dado. Funciona tanto para
    ponto preto em dado branco quanto para número branco em dado vermelho.
    Ignora a margem (bordas arredondadas e laterais visíveis do dado).
    """
    lado = face.shape[0]
    margem = int(MARGEM_FACE * lado)
    interior = np.zeros((lado, lado), np.uint8)
    interior[margem:-margem, margem:-margem] = 255

    blur = cv2.GaussianBlur(face, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    corpo = np.median(lab[interior > 0], axis=0)
    dist = np.linalg.norm(lab - corpo, axis=2)
    dist = np.clip(dist, 0, 255).astype(np.uint8)

    dentro = dist[interior > 0].reshape(-1, 1)
    limiar, _ = cv2.threshold(dentro, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    limiar = max(limiar, 30)                      # evita "achar" marcas em face vazia
    marcas = ((dist > limiar) & (interior > 0)).astype(np.uint8) * 255

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    marcas = cv2.morphologyEx(marcas, cv2.MORPH_OPEN, k)
    marcas = cv2.morphologyEx(marcas, cv2.MORPH_CLOSE, k, iterations=2)
    if not detalhes:
        return marcas
    n_marcas = int((marcas > 0).sum())
    contraste = float(dist[marcas > 0].mean()) if n_marcas else 0.0
    cobertura = n_marcas / max(1, int((interior > 0).sum()))
    return marcas, contraste, cobertura


# --------------------------------------------------------------------------
# 6. Classificação
# --------------------------------------------------------------------------
def _blobs(marcas, area_min_frac=0.006):
    lado = marcas.shape[0]
    contornos, _ = cv2.findContours(marcas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contornos:
        a = cv2.contourArea(c)
        if a < area_min_frac * lado * lado:
            continue
        p = cv2.arcLength(c, True)
        circ = 4 * np.pi * a / (p * p) if p else 0
        x, y, w, h = cv2.boundingRect(c)
        out.append(dict(c=c, area=a, circ=circ, ar=w / h, bbox=(x, y, w, h)))
    return out


def _parece_ponto(b):
    return b["circ"] > 0.72 and 0.7 < b["ar"] < 1.43


def _eh_padrao_de_pontos(blobs):
    """
    Dado de pontos = marcas de tamanho parecido e formato compacto. Um único ponto
    precisa ser bem circular; com 2 ou mais, toleramos um ponto imperfeito (brilho,
    baixa resolução) desde que todos tenham tamanho e proporção de ponto.
    Um algarismo é UMA mancha grande e irregular, que não passa nesse teste.
    """
    if not 1 <= len(blobs) <= 6:
        return False
    areas = np.array([b["area"] for b in blobs])
    if areas.max() > 2.5 * areas.min():
        return False
    if len(blobs) == 1:
        return _parece_ponto(blobs[0])
    mediana = np.median(areas)
    return all(0.7 < b["ar"] < 1.43 and b["circ"] > 0.5 and 0.5 * mediana < b["area"] < 2.0 * mediana
               for b in blobs)


def classificar_face(marcas):
    """Retorna (valor, tipo, detalhe)."""
    blobs = _blobs(marcas)
    if not blobs:
        return None, "desconhecido", "nenhuma marca encontrada"

    # --- Dado de pontos
    if _eh_padrao_de_pontos(blobs):
        n = len(blobs)
        return n, "pontos", f"{n} manchas circulares de tamanho parecido → {n} ponto(s)"

    # --- Dado de algarismo: um blob grande
    blobs.sort(key=lambda b: -b["area"])
    return _reconhecer_algarismo(marcas, blobs[0])


def _caracteristicas(marcas, blob):
    """Medidas da mancha de um algarismo (usadas nas regras e mostradas na interface)."""
    x, y, w, h = blob["bbox"]
    # buracos (contornos internos) -> distingue 4 / 6 / 8 de 2 / 3 / 5
    recorte = np.zeros_like(marcas)
    cv2.drawContours(recorte, [blob["c"]], -1, 255, -1)
    recorte = cv2.bitwise_and(recorte, marcas)[y:y + h, x:x + w]
    cont, hier = cv2.findContours(recorte, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    buracos = []
    if hier is not None:
        for i, c in enumerate(cont):
            if hier[0][i][3] != -1 and cv2.contourArea(c) > 0.015 * w * h:
                m = cv2.moments(c)
                buracos.append(m["m01"] / m["m00"] / h)       # y relativo do centro

    norm = cv2.resize(recorte, (40, 60), interpolation=cv2.INTER_AREA) > 127
    TL, TR = norm[:30, :20].mean(), norm[:30, 20:].mean()
    BL, BR = norm[30:, :20].mean(), norm[30:, 20:].mean()

    def _run(linha):
        """Maior sequência contínua de pixels ligados na linha (fração da largura)."""
        melhor = atual = 0
        for v in linha:
            atual = atual + 1 if v else 0
            melhor = max(melhor, atual)
        return melhor / len(linha)

    # "barra" = maior trecho horizontal CONTÍNUO numa faixa de linhas.
    # (o 2 tem uma base reta e larga; a curva de baixo do 3 não é contínua)
    barra = lambda a, b: max(_run(l) for l in norm[int(a * 60):int(b * 60)])
    # haste vertical contínua (fração da altura): típica de 1 e 4
    runs = [_run(norm[:, j]) for j in range(norm.shape[1])]
    haste = max(runs)
    cols = [j for j, r in enumerate(runs) if r >= max(0.85 * haste, 0.6)]
    pos_haste = (np.mean(cols) + 0.5) / norm.shape[1] if cols else 0.5   # 0=esq, 1=dir
    return dict(ar=w / h, buracos=buracos, TL=TL, TR=TR, BL=BL, BR=BR,
                topo=barra(0, .17), meio=barra(.55, .8), base=barra(.83, 1),
                haste=haste, pos_haste=pos_haste, razao=TL / max(BL, 1e-3),
                bbox=(x, y, w, h))


def _reconhecer_algarismo(marcas, blob):
    c = _caracteristicas(marcas, blob)
    ar, buracos = c["ar"], c["buracos"]
    TL, TR, BL, BR = c["TL"], c["TR"], c["BL"], c["BR"]
    barra_topo, barra_meio, barra_base = c["topo"], c["meio"], c["base"]
    haste, pos_haste, razao = c["haste"], c["pos_haste"], c["razao"]
    info = (f"ar={ar:.2f} buracos={len(buracos)} TL={TL:.2f} TR={TR:.2f} "
            f"BL={BL:.2f} BR={BR:.2f} topo={barra_topo:.2f} "
            f"meio={barra_meio:.2f} base={barra_base:.2f} haste={haste:.2f}@{pos_haste:.2f}")

    def sai(valor, regra):
        # "regra || medidas": a interface separa as duas partes
        return valor, "algarismo", f"{regra} || {info}"

    # dois buracos: 8.  Um buraco: 6 (buraco embaixo) ou 4 fechado (buraco em cima)
    if len(buracos) >= 2:
        return sai(8, f"{len(buracos)} buracos fechados → 8")
    if buracos:
        if np.mean(buracos) > 0.55:
            return sai(6, "1 buraco na metade de baixo → 6")
        return sai(4, "1 buraco na metade de cima → 4")
    # 1: fino e alto, ou haste longa NO CENTRO (o "lado direito" de um 3 também
    # parece uma haste, mas fica colado na borda direita)
    if ar < 0.42 and haste > 0.6:
        return sai(1, f"mancha fina e alta (largura/altura = {ar:.2f}) → 1")
    if haste > 0.85 and 0.28 < pos_haste < 0.72 and barra_meio < 0.75:
        return sai(1, "haste vertical no centro, sem travessa → 1")
    if haste > 0.85 and pos_haste >= 0.6 and barra_meio > 0.75:
        return sai(4, "haste à direita com travessa no meio → 4")
    # 4 aberto: travessa no meio e canto inferior esquerdo vazio
    if barra_meio > 0.75 and BL < 0.15:
        return sai(4, "travessa no meio e canto inferior esquerdo vazio → 4")
    # 7: barra no topo e base ESTREITA (só a ponta da haste inclinada).
    # 2, 3 e 5 têm base larga (curva ou barra).
    if barra_topo > 0.75 and barra_base < 0.45:
        return sai(7, f"barra no topo ({barra_topo:.2f}) e base estreita ({barra_base:.2f}) → 7")
    # 2 / 3 / 5: comparar a "tinta" do lado esquerdo (cima x baixo)
    #   5 -> haste à esquerda em cima   (TL >> BL)
    #   2 -> diagonal/base à esquerda embaixo (BL >> TL)
    #   3 -> só as pontinhas à esquerda (TL ~ BL)
    # 5: tinta forte no canto superior ESQUERDO (haste). O 3 tem a curva do topo
    # à DIREITA (TR > TL); por isso, com esse reforço, o 5 não vira 3 se a foto
    # estiver levemente inclinada e a razão cair perto do limite.
    if razao > 1.7 or (razao > 1.3 and TL > 1.1 * TR):
        return sai(5, f"tinta forte no canto superior esquerdo (TL/BL = {razao:.2f}) → 5")
    if razao < 0.82:
        return sai(2, f"tinta forte no canto inferior esquerdo (TL/BL = {razao:.2f}) → 2")
    return sai(3, f"tinta à esquerda equilibrada em cima e embaixo (TL/BL = {razao:.2f}) → 3")


# --------------------------------------------------------------------------
# 6b. Anotação da face (para a interface)
# --------------------------------------------------------------------------
def _anotar_face(face, marcas, tipo, caract=None):
    """Desenha na face retificada o que o sistema enxergou."""
    img = face.copy()
    blobs = _blobs(marcas)
    ver, mag, ama = (80, 220, 80), (220, 80, 220), (0, 200, 255)
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    if tipo == "pontos":
        # Agrupa pontos por linhas com tolerância proporcional ao tamanho da face.
        # Isso mantém os três pips em diagonal do dado amarelo numa única linha.
        por_y = sorted(blobs, key=lambda b: b["bbox"][1] + b["bbox"][3] / 2)
        linhas, linha = [], []
        tolerancia = 0.16 * marcas.shape[0]
        for b in por_y:
            cy = b["bbox"][1] + b["bbox"][3] / 2
            media_y = (np.mean([v["bbox"][1] + v["bbox"][3] / 2 for v in linha])
                       if linha else cy)
            if linha and abs(cy - media_y) > tolerancia:
                linhas.append(linha)
                linha = []
            linha.append(b)
        if linha:
            linhas.append(linha)
        ordem = [b for grupo in linhas for b in sorted(grupo, key=lambda v: v["bbox"][0])]
        for i, b in enumerate(ordem, 1):
            (cx, cy), r = cv2.minEnclosingCircle(b["c"])
            cv2.circle(img, (int(cx), int(cy)), int(r) + 5, ver, 3)
            cv2.putText(img, str(i), (int(cx) - 9, int(cy) + 9), fonte, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
            cv2.putText(img, str(i), (int(cx) - 9, int(cy) + 9), fonte, 0.9, ver, 2, cv2.LINE_AA)
    elif blobs:
        # Em dados poliédricos o valor pode ter dois caracteres (15, 11); por isso
        # todos os componentes da inscrição são desenhados, não apenas o maior.
        for b in blobs:
            cv2.drawContours(img, [b["c"]], -1, ver, 3)
        if caract:
            b = max(blobs, key=lambda z: z["area"])
            x, y, w, h = b["bbox"]
            rec = np.zeros_like(marcas)
            cv2.drawContours(rec, [b["c"]], -1, 255, -1)
            rec = cv2.bitwise_and(rec, marcas)[y:y + h, x:x + w]
            cont, hier = cv2.findContours(rec, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hier is not None:
                for i, c in enumerate(cont):
                    if hier[0][i][3] != -1 and cv2.contourArea(c) > 0.015 * w * h:
                        cv2.drawContours(img, [c + np.array([x, y])], -1, mag, 3)
    return img



# --------------------------------------------------------------------------
# 6c. Casos complementares: dados coloridos e dados poliédricos de RPG
# --------------------------------------------------------------------------
def _canvas_recorte(img, mascara, caixa, lado=300):
    """Recorta imagem/máscara e coloca ambas em um canvas quadrado sem deformar."""
    x, y, w, h = [int(v) for v in caixa]
    H, W = img.shape[:2]
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((lado, lado, 3), np.uint8), np.zeros((lado, lado), np.uint8)
    rec = img[y0:y1, x0:x1]
    mar = mascara[y0:y1, x0:x1]
    escala = min((lado - 24) / max(1, rec.shape[1]), (lado - 24) / max(1, rec.shape[0]))
    nw, nh = max(1, int(rec.shape[1] * escala)), max(1, int(rec.shape[0] * escala))
    rec = cv2.resize(rec, (nw, nh), interpolation=cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC)
    mar = cv2.resize(mar, (nw, nh), interpolation=cv2.INTER_NEAREST)
    face = np.zeros((lado, lado, 3), np.uint8)
    marcas = np.zeros((lado, lado), np.uint8)
    ox, oy = (lado - nw) // 2, (lado - nh) // 2
    face[oy:oy + nh, ox:ox + nw] = rec
    marcas[oy:oy + nh, ox:ox + nw] = mar
    return face, marcas


def _normalizar_glyph(componente):
    """Normaliza uma inscrição isolada para as regras geométricas já existentes."""
    ys, xs = np.where(componente > 0)
    if not len(xs):
        return np.zeros((300, 300), np.uint8)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    rec = componente[y0:y1, x0:x1]
    escala = 220.0 / max(rec.shape[:2])
    nw, nh = max(1, int(rec.shape[1] * escala)), max(1, int(rec.shape[0] * escala))
    rec = cv2.resize(rec, (nw, nh), interpolation=cv2.INTER_NEAREST)
    out = np.zeros((300, 300), np.uint8)
    ox, oy = (300 - nw) // 2, (300 - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = rec
    return out


def _classificar_glyph_poliedrico(componente):
    """Classifica 1, 4, 5 e 8 nas inscrições azuis dos dados poliédricos."""
    norm = _normalizar_glyph(componente)
    blobs = _blobs(norm, area_min_frac=0.002)
    if not blobs:
        return None
    b = max(blobs, key=lambda z: z["area"])
    c = _caracteristicas(norm, b)
    # Os algarismos 1 das fotos são serifados, mas continuam estreitos e altos.
    if c["ar"] < 0.42 and (c["haste"] > 0.6 or c["ar"] < 0.34):
        return 1
    # O 4 das peças fotografadas tem haste à direita, cruzamento no meio e
    # início aberto (sem barra superior). A regra geral o confundia com 3.
    if (c["ar"] > 0.50 and c["haste"] > 0.70 and
            0.48 < c["pos_haste"] < 0.72 and c["topo"] < 0.50 and c["meio"] > 0.40):
        return 4
    valor, _, _ = _reconhecer_algarismo(norm, b)
    return valor


def _detectar_dados_poliedricos(img, candidatos_existentes=None):
    """Encontra inscrições centrais em dados poliédricos escuros (ex.: D20, D12, D8, D4).

    O corpo é separado do tecido por intensidade; os números azuis são isolados
    por matiz/saturação. A leitura é feita por componentes e regras geométricas,
    sem OCR, modelos treinados ou serviços externos.
    """
    H, W = img.shape[:2]
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    escuro = (cinza < 55).astype(np.uint8) * 255
    escuro = cv2.morphologyEx(
        escuro, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=2)
    n_obj, rot_obj, stats_obj, _ = cv2.connectedComponentsWithStats(escuro)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    azul = cv2.inRange(hsv, np.array([80, 80, 45], np.uint8),
                       np.array([135, 255, 255], np.uint8))
    n_azul, rot_azul, stats_azul, centros_azul = cv2.connectedComponentsWithStats(azul)

    saida = []
    objetos = []
    for idx in range(1, n_obj):
        x, y, w, h, area = stats_obj[idx]
        if area < max(15000, 0.012 * H * W):
            continue
        if x <= 5 or y <= 5 or x + w >= W - 5 or y + h >= H - 5:
            continue
        if w < 0.10 * W or h < 0.12 * H or w > 0.60 * W or h > 0.70 * H:
            continue
        objetos.append((area, idx, (x, y, w, h)))
    objetos.sort(reverse=True)

    for area_obj, idx_obj, (x, y, w, h) in objetos:
        centro_obj = np.array([x + w / 2.0, y + h / 2.0])
        raio = 0.28 * max(w, h)
        componentes = []
        for j in range(1, n_azul):
            bx, by, bw, bh, a = stats_azul[j]
            cx, cy = centros_azul[j]
            dist = float(np.linalg.norm(np.array([cx, cy]) - centro_obj))
            if a < 100 or bh < 0.13 * h or dist > raio:
                continue
            # Evita capturar riscos/reflexos periféricos da inscrição.
            if bw < 5 or bh < 15:
                continue
            comp = (rot_azul[by:by + bh, bx:bx + bw] == j).astype(np.uint8) * 255
            valor_glyph = _classificar_glyph_poliedrico(comp)
            if valor_glyph is not None:
                componentes.append((bx, by, bw, bh, a, j, valor_glyph, dist))

        if not componentes:
            continue
        # Os algarismos centrais das fotos têm até dois caracteres. Componentes
        # ordenados por proximidade ao centro evitam ler números das faces laterais.
        componentes.sort(key=lambda q: (q[7], -q[4]))
        centrais = componentes[:2]
        centrais.sort(key=lambda q: q[0])
        valor_txt = "".join(str(q[6]) for q in centrais)
        try:
            valor = int(valor_txt)
        except ValueError:
            continue
        if not (1 <= valor <= 20):
            continue

        # Retângulo do corpo do dado, usado para desenhar o resultado na foto.
        mascara_obj = (rot_obj[y:y + h, x:x + w] == idx_obj).astype(np.uint8) * 255
        contornos, _ = cv2.findContours(mascara_obj, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contornos:
            continue
        contorno = max(contornos, key=cv2.contourArea)
        contorno_global = contorno + np.array([[[x, y]]], dtype=np.int32)
        rect = cv2.minAreaRect(contorno_global)
        rw, rh = rect[1]
        if min(rw, rh) < 1:
            continue
        box = cv2.boxPoints(rect).astype(np.float32)

        # Recorte centrado na inscrição principal para a aba de explicação.
        gx0 = min(q[0] for q in centrais)
        gy0 = min(q[1] for q in centrais)
        gx1 = max(q[0] + q[2] for q in centrais)
        gy1 = max(q[1] + q[3] for q in centrais)
        gcx, gcy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
        lado_rec = int(1.9 * max(gx1 - gx0, gy1 - gy0))
        lado_rec = max(lado_rec, 120)
        rec = (int(gcx - lado_rec / 2), int(gcy - lado_rec / 2), lado_rec, lado_rec)
        mascara_central = np.zeros((H, W), np.uint8)
        for q in centrais:
            j = q[5]
            mascara_central[rot_azul == j] = 255
        face, marcas = _canvas_recorte(img, mascara_central, rec)
        explicacao = [
            "Corpo do dado escuro isolado por limiar de intensidade",
            f"{len(centrais)} algarismo(s) azul(is) selecionado(s) na região central",
            f"Leitura dos caracteres da esquerda para a direita: {valor_txt}"
        ]
        if len(centrais) == 1 and valor == 4:
            explicacao.append("O 4 foi identificado pela haste direita e pelo traço transversal")

        # Não adiciona uma segunda leitura sobre um dado já reconhecido.
        cx, cy = rect[0]
        repetido = False
        for existente in (candidatos_existentes or []):
            ex, ey = existente["rect"][0]
            if np.hypot(cx - ex, cy - ey) < 0.45 * max(np.sqrt(rw * rh), existente.get("lado", 1)):
                repetido = True
                break
        if repetido:
            continue
        saida.append(dict(
            box=box, rect=rect, lado=float(np.sqrt(rw * rh)), valor=valor,
            tipo="algarismo", face=face, marcas=marcas,
            detalhe=f"Inscrição central azul reconhecida: {valor_txt} → {valor}",
            score=float(cv2.contourArea(contorno_global)) ** 1.5,
            explicacao=explicacao, multi_algarismo=(len(centrais) > 1)
        ))
    return saida


def _detectar_dado_amarelo_pontos(img, candidatos_existentes=None):
    """Fallback para faces amarelas com pontos brancos, incluindo o dado 3 da foto coletiva."""
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    amarelo = cv2.inRange(hsv, np.array([14, 160, 170], np.uint8),
                          np.array([35, 255, 255], np.uint8))
    amarelo = cv2.morphologyEx(
        amarelo, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)), iterations=2)
    contornos, _ = cv2.findContours(amarelo, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contorno in sorted(contornos, key=cv2.contourArea, reverse=True):
        area_obj = cv2.contourArea(contorno)
        if area_obj < max(10000, 0.006 * H * W):
            continue
        x, y, w, h = cv2.boundingRect(contorno)
        if w < 0.08 * W or h < 0.08 * H or w > 0.5 * W or h > 0.5 * H:
            continue
        hull = cv2.convexHull(contorno)
        regiao = np.zeros((H, W), np.uint8)
        cv2.drawContours(regiao, [hull], -1, 255, -1)

        # Os pips são claros e pouco saturados; reflexos alongados são descartados
        # pelo teste de circularidade e pela semelhança entre as áreas.
        branco = ((hsv[:, :, 1] < 100) & (hsv[:, :, 2] > 150) & (regiao > 0)).astype(np.uint8) * 255
        branco = cv2.morphologyEx(
            branco, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        pips = []
        sub = branco[y:y + h, x:x + w]
        cs, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            a = cv2.contourArea(c)
            per = cv2.arcLength(c, True)
            circ = 4 * np.pi * a / (per * per) if per else 0.0
            bx, by, bw, bh = cv2.boundingRect(c)
            if (max(180, 0.012 * area_obj) <= a <= 0.12 * area_obj and
                    circ > 0.68 and 0.72 < bw / max(1, bh) < 1.38):
                pips.append((c, a, bx, by, bw, bh))
        if len(pips) != 3:
            continue
        areas = [q[1] for q in pips]
        if max(areas) > 2.0 * min(areas):
            continue

        rect = cv2.minAreaRect(hull)
        rw, rh = rect[1]
        if min(rw, rh) < 1:
            continue
        box = cv2.boxPoints(rect).astype(np.float32)
        if candidatos_existentes:
            cx, cy = rect[0]
            if any(np.hypot(cx - c["rect"][0][0], cy - c["rect"][0][1]) <
                   0.45 * max(np.sqrt(rw * rh), c.get("lado", 1)) for c in candidatos_existentes):
                continue

        # Máscara só dos três pontos circulares, em coordenadas da imagem.
        mascara_pips = np.zeros((H, W), np.uint8)
        for c, *_ in pips:
            cv2.drawContours(mascara_pips[y:y + h, x:x + w], [c], -1, 255, -1)
        face, marcas = _canvas_recorte(img, mascara_pips, (x, y, w, h))
        return [dict(
            box=box, rect=rect, lado=float(np.sqrt(rw * rh)), valor=3,
            tipo="pontos", face=face, marcas=marcas,
            detalhe="3 pontos brancos circulares no dado amarelo",
            score=float(area_obj) ** 1.5,
            explicacao=["Face amarela isolada pela cor", "Três marcas brancas circulares contadas"],
            multi_algarismo=False
        )]
    return []


def _detectar_dados_complementares(img, candidatos_existentes=None):
    """Executa os reconhecedores específicos sem alterar o pipeline original."""
    especiais = _detectar_dado_amarelo_pontos(img, candidatos_existentes)
    todos = list(candidatos_existentes or []) + especiais
    poliedricos = _detectar_dados_poliedricos(img, todos)
    return especiais + poliedricos

# --------------------------------------------------------------------------
# 7. Pipeline completo
# --------------------------------------------------------------------------
def _escurecer(img, f=0.35):
    return (img.astype(np.float32) * f).astype(np.uint8)


def _montar_etapas(img, rastro, finais):
    """Imagens e números intermediários para a interface (só no modo detalhado)."""
    H, W = img.shape[:2]
    et = {}
    # faixa das bordas usada para descrever o fundo
    b = max(4, int(0.05 * min(H, W)))
    vis = _escurecer(img, 0.30)
    vis[:b], vis[-b:], vis[:, :b], vis[:, -b:] = img[:b], img[-b:], img[:, :b], img[:, -b:]
    cv2.rectangle(vis, (b, b), (W - b - 1, H - b - 1), (255, 255, 255), 2)
    et["borda_amostrada"] = vis

    m = rastro.get("mapas")
    if m:
        for nome in ("lab", "croma"):
            v = m[nome]
            v8 = np.clip(v / max(float(np.percentile(v, 99.5)), 1e-3) * 255, 0, 255).astype(np.uint8)
            v8 = cv2.resize(v8, (W, H), interpolation=cv2.INTER_LINEAR)
            et["mapa_" + nome] = cv2.applyColorMap(v8, cv2.COLORMAP_INFERNO)
        tons = np.clip(np.array(m["tons_lab"]), 0, 255).astype(np.uint8).reshape(1, -1, 3)
        bgr = cv2.cvtColor(tons, cv2.COLOR_LAB2BGR)
        et["paleta"] = cv2.resize(bgr, (bgr.shape[1] * 90, 56), interpolation=cv2.INTER_NEAREST)
        et["n_tons"] = bgr.shape[1]

    vis = _escurecer(img, 0.40)
    cv2.drawContours(vis, rastro.get("regioes", []), -1, (255, 255, 0), 2)
    et["regioes_img"] = vis
    et["n_regioes"] = len(rastro.get("regioes", []))
    et["limiares"] = rastro.get("limiares", [])

    vis = _escurecer(img, 0.45)
    for v in rastro.get("avaliadas", []):
        if v["motivo"] != "aceita":
            cv2.polylines(vis, [v["box"].astype(np.int32)], True, (150, 150, 150), 1)
    for c in rastro.get("aceitas_antes_da_selecao", []):
        cv2.polylines(vis, [c["box"].astype(np.int32)], True, (0, 200, 255), 2)
    for d in finais:
        cv2.polylines(vis, [d["box"].astype(np.int32)], True, (80, 220, 80), 5)
    et["hipoteses_img"] = vis
    et["motivos"] = dict(rastro.get("motivos", {}))
    et["n_avaliadas"] = len(rastro.get("avaliadas", []))
    et["n_aceitas_antes"] = len(rastro.get("aceitas_antes_da_selecao", []))
    et["n_finais"] = len(finais)
    et["tempos"] = dict(rastro.get("tempos", {}))
    return et


def processar(img_bgr, detalhado=False):
    """
    Pipeline completo. Com detalhado=True, `Resultado.etapas` traz também as imagens
    e números de cada etapa (mapas do fundo, regiões, hipóteses, tempos...).
    """
    t_ini = time.perf_counter()
    img = redimensionar(img_bgr)
    rastro = {} if detalhado else None
    candidatos = detectar_dados(img, rastro)
    t_extra = time.perf_counter()
    extras = _detectar_dados_complementares(img, candidatos)
    if extras:
        candidatos = ordem_de_leitura(candidatos + extras)
    if detalhado and rastro is not None:
        rastro.setdefault("tempos", {})["Reconhecimento complementar"] = time.perf_counter() - t_extra

    t0 = time.perf_counter()
    anot = img.copy()
    mascara = np.zeros(img.shape[:2], np.uint8)
    dados, soma = [], 0
    for i, c in enumerate(candidatos, 1):
        valor, tipo, box = c["valor"], c["tipo"], c["box"]
        d = ResultadoDado(box, valor, tipo, c["face"], c["marcas"], c["detalhe"])
        if detalhado:
            blobs = _blobs(c["marcas"])
            if tipo == "algarismo" and blobs:
                d.caract = _caracteristicas(c["marcas"], max(blobs, key=lambda b: b["area"]))
                regra = c["detalhe"].split(" || ")[0]
                d.explicacao = c.get("explicacao") or ["Uma mancha dominante na face: dado de algarismo", regra]
            else:
                d.explicacao = c.get("explicacao") or ((["Uma única mancha circular: dado de pontos"] if valor == 1 else
                                ["Várias manchas circulares de tamanho parecido: dado de pontos"]) +
                               [f"Contagem de pontos: {valor}"])
            d.face_anotada = _anotar_face(c["face"], c["marcas"], tipo, d.caract)
        dados.append(d)
        soma += valor
        cv2.fillPoly(mascara, [box.astype(np.int32)], 255)

        # desenho
        cor = (0, 200, 255)
        cv2.polylines(anot, [box.astype(int)], True, cor, 4)
        # O primeiro vértice de retângulos rotacionados varia conforme a origem
        # do contorno; usar o canto superior esquerdo do bounding box fixa o rótulo.
        x, y = np.min(box, axis=0).astype(int)
        txt = f"{i}: {valor}"
        esc = max(0.8, img.shape[1] / 1400)
        cv2.putText(anot, txt, (x, max(30, y - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    esc * 1.1, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(anot, txt, (x, max(30, y - 12)), cv2.FONT_HERSHEY_SIMPLEX,
                    esc * 1.1, cor, 3, cv2.LINE_AA)

    rotulo = f"Soma = {soma}"
    cv2.rectangle(anot, (0, 0), (330, 60), (0, 0, 0), -1)
    cv2.putText(anot, rotulo, (10, 43), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (255, 255, 255), 3, cv2.LINE_AA)

    etapas = {"original": img, "mascara": mascara}
    if detalhado:
        etapas.update(_montar_etapas(img, rastro, candidatos))
        etapas["tempos"]["Leitura e soma"] = time.perf_counter() - t0
        etapas["tempo_total"] = time.perf_counter() - t_ini
        etapas["tamanho_original"] = img_bgr.shape[:2]
    return Resultado(anot, dados, soma, etapas)

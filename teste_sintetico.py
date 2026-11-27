"""Gera dados sintéticos (pontos 1-6 e algarismos 1-6) e mede a taxa de acerto."""
import cv2, numpy as np, random
from PIL import Image, ImageDraw, ImageFont
from dados_core import processar

FONTES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
          "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]
POS = {1:[(.5,.5)],2:[(.28,.28),(.72,.72)],3:[(.28,.28),(.5,.5),(.72,.72)],
       4:[(.28,.28),(.72,.28),(.28,.72),(.72,.72)],
       5:[(.28,.28),(.72,.28),(.5,.5),(.28,.72),(.72,.72)],
       6:[(.28,.25),(.72,.25),(.28,.5),(.72,.5),(.28,.75),(.72,.75)]}

FUNDOS={'verde':((60,110,40),10),'madeira':((70,110,150),22),
        'branco':((235,235,235),5),'cinza':((120,120,120),8)}   # BGR, ruído

def fundo(w,h):
    rng=np.random.default_rng(1)
    cor,ruido=FUNDOS[FUNDO_ATUAL]
    f=np.full((h,w,3),cor,np.uint8)
    f=np.clip(f+rng.normal(0,ruido,f.shape),0,255)
    if FUNDO_ATUAL=='madeira':      # veios horizontais
        f=f*(0.85+0.15*np.sin(np.arange(h)/3.0))[:,None,None]
    return np.clip(f,0,255).astype(np.uint8)

FUNDO_ATUAL='verde'

def dado(valor, modo, cor, lado=300, fonte=None):
    # desenha o dado numa tela maior para a rotação não cortar os cantos
    corpo,marca=((235,235,230),(20,20,20)) if cor=='branco' else ((40,30,150),(235,235,235))
    im=Image.new('RGB',(lado,lado),corpo[::-1]); d=ImageDraw.Draw(im)
    if modo=='pontos':
        for px,py in POS[valor]:
            r=lado*.09; d.ellipse([px*lado-r,py*lado-r,px*lado+r,py*lado+r],fill=marca[::-1])
    else:
        f=ImageFont.truetype(fonte,int(lado*.6))
        d.text((lado/2,lado/2),str(valor),font=f,fill=marca[::-1],anchor='mm')
    a=np.array(im)[:,:,::-1].copy()
    return cv2.copyMakeBorder(a,60,60,60,60,cv2.BORDER_CONSTANT,value=(0,255,0))

def cena(dados, angulos):
    W=380*len(dados)+100; img=fundo(W,520)
    for i,(d,ang) in enumerate(zip(dados,angulos)):
        cx,cy=190+i*380+50,260
        n=d.shape[0]; M=cv2.getRotationMatrix2D((n/2,n/2),ang,1)
        rot=cv2.warpAffine(d,M,(n,n),borderValue=(0,255,0))
        base=np.zeros((n,n),np.uint8); base[60:-60,60:-60]=255
        mk=cv2.warpAffine(base,M,(n,n))
        n=d.shape[0]; y0,x0=cy-n//2,cx-n//2
        sh=np.zeros(img.shape[:2],np.float32)
        sh[y0+60+40:y0+n-60+40,x0+60:x0+n-60]=1
        sh=cv2.GaussianBlur(sh,(0,0),18)[:,:,None]
        img[:]=(img*(1-0.55*sh)).astype(np.uint8)
        roi=img[y0:y0+n,x0:x0+n]; roi[mk>0]=rot[mk>0]
    return img

def main(fundo_nome='verde'):
  global FUNDO_ATUAL
  FUNDO_ATUAL=fundo_nome
  random.seed(0); ok=tot=0; erros=[]
  for modo in ('pontos','algarismo'):
      for cor in ('branco','vermelho'):
          for fonte in (FONTES if modo=='algarismo' else [None]):
              for v in range(1,7):
                  ang=random.choice([0,0,8,-10,15])
                  r=processar(cena([dado(v,modo,cor,fonte=fonte)],[ang]))
                  got=r.dados[0].valor if r.dados else None
                  tot+=1; ok+=got==v
                  if got!=v: erros.append((modo,cor,fonte.split('/')[-1] if fonte else '-',v,got,ang))
  print(f"[{fundo_nome}] acertos: {ok}/{tot}")
  for e in erros: print("ERRO",e)


if __name__=='__main__':
  for nome in FUNDOS: main(nome)

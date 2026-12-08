import os, numpy as np, pandas as pd
from sklearn import metrics
D=os.path.dirname(os.path.abspath(__file__))
E=pd.read_csv(D+'/escores_teste.csv'); y=E.rotulo.values
foto=E.imagem.str.split('/').str[-1].str.split('-').str[0].values
SH=[1,2,4,8]; col=lambda m,s:E[f'{m} | {s}img | s42'].values
M=['FoundAD','Memória normal','Rotulada por patch','Fusão FoundAD + memória','Fusão memória + rotulada','Fusão FoundAD + rotulada','Fusão FoundAD + memória + rotulada']
rng=np.random.default_rng(0); N=len(y); B=1000
IDX=[rng.integers(0,N,N) for _ in range(B)]
fotos=np.unique(foto); pos={f:np.where(foto==f)[0] for f in fotos}
CL=[]
for _ in range(B):
    fs=rng.choice(fotos,len(fotos)); i=np.concatenate([pos[f] for f in fs])
    if 0<y[i].sum()<len(i): CL.append(i)
au=lambda sc,i:metrics.roc_auc_score(y[i],sc[i])
rows=[]
for s in SH:
    for m in M:
        sc=col(m,s); a=metrics.roc_auc_score(y,sc)
        bi=np.percentile([au(sc,i) for i in IDX],[2.5,97.5]); bc=np.percentile([au(sc,i) for i in CL],[2.5,97.5])
        rows.append(dict(shots=s,metodo=m,AUROC=a,ic_img_inf=bi[0],ic_img_sup=bi[1],ic_foto_inf=bc[0],ic_foto_sup=bc[1],AUPR=metrics.average_precision_score(y,sc)))
IC=pd.DataFrame(rows); IC.to_csv(D+'/ic_parede.csv',index=False)
pd.set_option('display.width',250); print(IC.round(3).to_string())
P=[]
for s in SH:
    for a,b in [('Rotulada por patch','FoundAD'),('FoundAD','Memória normal'),('Fusão FoundAD + rotulada','Rotulada por patch'),('Fusão memória + rotulada','Rotulada por patch')]:
        A,Bv=col(a,s),col(b,s); d=metrics.roc_auc_score(y,A)-metrics.roc_auc_score(y,Bv)
        dc=np.percentile([au(A,i)-au(Bv,i) for i in CL],[2.5,97.5])
        P.append(dict(shots=s,a=a,b=b,dif=d,ic_foto_inf=dc[0],ic_foto_sup=dc[1]))
PD=pd.DataFrame(P); PD.to_csv(D+'/diferencas_parede.csv',index=False); print(PD.round(3).to_string())
# AUROC por foto de teste (só fotos com as duas classes)
R=[]
for f in fotos:
    i=pos[f]
    if 0<y[i].sum()<len(i):
        R.append(dict(foto=f,n=len(i),fissuras=int(y[i].sum()),**{m:au(col(m,8),i) for m in M[:3]}))
R=pd.DataFrame(R); R.to_csv(D+'/auroc_por_foto_8img.csv',index=False); print(R.round(3).to_string())
from scipy.stats import spearmanr
for s in SH: print(s,'spearman FA-Mem',round(spearmanr(col('FoundAD',s),col('Memória normal',s)).correlation,3),'FA-Rot',round(spearmanr(col('FoundAD',s),col('Rotulada por patch',s)).correlation,3))

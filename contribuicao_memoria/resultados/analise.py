import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn import metrics
D=os.path.dirname(os.path.abspath(__file__)); os.makedirs(D+'/figuras',exist_ok=True)
C=['#257de0','#f47230','#00b894','#f2a600']; INK='#2b2b2b'; GR='#9c9c9c'
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':8,'axes.edgecolor':GR,'axes.labelcolor':INK,
 'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,
 'legend.frameon':False,'lines.linewidth':2,'lines.markersize':5,'savefig.dpi':300,'savefig.bbox':'tight','axes.titlesize':8.5})
T=pd.read_csv(D+'/tabela_contribuicao.csv')
M=pd.read_csv(D+'/escores_memoria.csv'); M.columns=[c.strip() for c in M.columns]
E=pd.read_csv(D+'/../../resultados/escores_por_imagem.csv'); E.columns=[c.strip().replace('\\','') for c in E.columns]
y=M.rotulo.values; z=lambda v:(v-v.mean())/(v.std()+1e-8)
MET=['FoundAD','Memória de patches','Fusão FoundAD + memória','Fusão + memória rotulada']
MK={'FoundAD':'o','Memória de patches':'s','Fusão FoundAD + memória':'^','Fusão + memória rotulada':'D'}
LAB={'FoundAD':'FoundAD (projetor treinado)','Memória de patches':'Memória de patches (sem treino)','Fusão FoundAD + memória':'Fusão FoundAD + memória','Fusão + memória rotulada':'Fusão + memória rotulada'}
def sc(m,s):
    fa=E[f'escore_{s}shot_seed42'].values; me=M[f'memoria_{s}shot_K10'].values; lab=M.memoria_rotulada.values
    return {'FoundAD':fa,'Memória de patches':me,'Fusão FoundAD + memória':z(fa)+z(me),'Fusão + memória rotulada':z(fa)+z(me)+z(lab)}[m]
# check reproduction
for s in [1,2,4,8]:
    for m in MET:
        a=metrics.roc_auc_score(y,sc(m,s)); b=T[(T.metodo==m)&(T.shots==s)&(T.K==10)].AUROC.iloc[0]
        assert abs(a-b)<1e-4,(m,s,a,b)
print('reprodução OK')
# bootstrap
rng=np.random.default_rng(0); B=2000; idx=[rng.integers(0,len(y),len(y)) for _ in range(B)]
def boot(v): 
    r=[metrics.roc_auc_score(y[i],v[i]) for i in idx]; return np.percentile(r,[2.5,97.5])
def bdiff(a,b):
    r=[metrics.roc_auc_score(y[i],a[i])-metrics.roc_auc_score(y[i],b[i]) for i in idx]; return np.mean(r),*np.percentile(r,[2.5,97.5])
rows=[]
for s in [1,2,4,8]:
    for m in MET:
        v=sc(m,s); lo,hi=boot(v); rows.append(dict(shots=s,metodo=m,AUROC=metrics.roc_auc_score(y,v),ic_lo=lo,ic_hi=hi))
IC=pd.DataFrame(rows); IC.to_csv(D+'/ic_bootstrap_K10.csv',index=False); print(IC.round(3).to_string())
lab=M.memoria_rotulada.values; print('rotulada sozinha',metrics.roc_auc_score(y,lab),boot(lab))
print('--- diferenças pareadas (K=10)')
for s in [1,2,4,8]:
    print(s,'Mem-FA',np.round(bdiff(sc('Memória de patches',s),sc('FoundAD',s)),3),
          'FusLab-Mem',np.round(bdiff(sc('Fusão + memória rotulada',s),sc('Memória de patches',s)),3),
          'Fus-Mem',np.round(bdiff(sc('Fusão FoundAD + memória',s),sc('Memória de patches',s)),3))
print('--- correlação de Spearman FA x Mem')
from scipy.stats import spearmanr
for s in [1,8]:
    print(s, spearmanr(sc('FoundAD',s),sc('Memória de patches',s)).correlation)
# erros no limiar de melhor F1
def pred(v):
    p,r,t=metrics.precision_recall_curve(y,v); f=2*p*r/np.clip(p+r,1e-8,None); b=int(np.argmax(f[:-1])); return v>=t[b]
pf=pred(sc('FoundAD',1)); pm=pred(sc('Memória de patches',1))
print('1shot FP FA',((pf)&(y==0)).sum(),'FP Mem',((pm)&(y==0)).sum(),'FP ambos',((pf)&(pm)&(y==0)).sum())
print('1shot FN FA',((~pf)&(y==1)).sum(),'FN Mem',((~pm)&(y==1)).sum(),'FN ambos',((~pf)&(~pm)&(y==1)).sum())
# alpha sweep (post-hoc)
al=np.linspace(0,1,21); AS={}
for s in [1,2,4,8]:
    fa=z(sc('FoundAD',s)); me=z(sc('Memória de patches',s))
    AS[s]=[metrics.roc_auc_score(y,a*fa+(1-a)*me) for a in al]
    print('alpha',s,'melhor',al[int(np.argmax(AS[s]))],round(max(AS[s]),3),'alpha0',round(AS[s][0],3))

# ---------- figuras
fig,ax=plt.subplots(1,2,figsize=(7,2.9),sharey=True)
for a,k in zip(ax,[10,50]):
    for i,m in enumerate(MET):
        d=T[(T.metodo==m)&(T.K==k)].sort_values('shots')
        a.plot(d.shots,d.AUROC,marker=MK[m],color=C[i],ms=6,mfc='white',mew=1.6,label=LAB[m])
    a.axhline(T[T.metodo=='Memória rotulada (sozinha)'].AUROC.iloc[0],color=GR,ls=':',lw=1.2,label='Memória rotulada sozinha (0.810)')
    a.set_xscale('log',base=2); a.set_xticks([1,2,4,8]); a.set_xticklabels(['1','2','4','8']); a.minorticks_off()
    a.set_xlabel('imagens normais de treino (shots)'); a.set_title(f'K = {k}',loc='left'); a.set_ylim(.78,.96)
ax[0].set_ylabel('AUROC por imagem')
h,l=ax[0].get_legend_handles_labels(); fig.legend(h,l,loc='upper center',ncol=3,bbox_to_anchor=(.5,1.13),fontsize=7)
fig.tight_layout(); fig.savefig(D+'/figuras/fig_metodos.png'); plt.close()

fig,a=plt.subplots(figsize=(3.4,3.0))
for i,m in enumerate(MET):
    v=sc(m,1); f,t,_=metrics.roc_curve(y,v); a.plot(f,t,color=C[i],lw=1.6,label=f'{LAB[m]} ({metrics.roc_auc_score(y,v):.3f})')
a.plot([0,1],[0,1],':',color=GR,lw=1); a.set_aspect('equal'); a.set_xlabel('taxa de falsos positivos'); a.set_ylabel('taxa de verdadeiros positivos')
a.legend(fontsize=6,loc='lower right'); fig.tight_layout(); fig.savefig(D+'/figuras/fig_roc_1shot.png'); plt.close()

fig,a=plt.subplots(figsize=(3.4,2.5))
for i,s in enumerate([1,2,4,8]):
    a.plot(al,AS[s],color=C[i],lw=1.6,label=f'{s} shot{"s" if s>1 else ""}')
a.set_xlabel('peso do FoundAD na fusão (α)'); a.set_ylabel('AUROC por imagem')
a.annotate('só memória',(0,.80),fontsize=6.5,color=GR); a.annotate('só FoundAD',(0.82,.80),fontsize=6.5,color=GR)
a.legend(fontsize=6.5,ncol=2); a.set_ylim(.79,.96); fig.tight_layout(); fig.savefig(D+'/figuras/fig_alpha.png'); plt.close()

fig,a=plt.subplots(figsize=(3.4,3.0))
fa=z(sc('FoundAD',1)); me=z(sc('Memória de patches',1))
a.scatter(fa[y==0],me[y==0],s=7,color=C[0],alpha=.6,label='sem fissura',lw=0)
a.scatter(fa[y==1],me[y==1],s=7,color=C[1],alpha=.6,label='com fissura',lw=0)
a.set_xlabel('escore FoundAD (z)'); a.set_ylabel('escore memória de patches (z)'); a.legend(fontsize=6.5,loc='upper left')
fig.tight_layout(); fig.savefig(D+'/figuras/fig_dispersao_1shot.png'); plt.close()
print('figuras ok')

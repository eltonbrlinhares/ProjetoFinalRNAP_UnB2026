import io, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn import metrics
import os; S=os.path.dirname(os.path.abspath(__file__))
C=['#257de0','#f47230','#00b894','#f2a600']; INK='#2b2b2b'; GR='#9c9c9c'
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':8,'axes.edgecolor':GR,'axes.labelcolor':INK,
 'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,
 'legend.frameon':False,'lines.linewidth':2,'lines.markersize':5,'savefig.dpi':300,'savefig.bbox':'tight','axes.titlesize':8.5})
T=pd.read_csv(S+'/tabela_experimentos.csv'); T.columns=[c.strip() for c in T.columns]
E=pd.read_csv(S+'/escores_por_imagem.csv'); E.columns=[c.strip().replace('\\','') for c in E.columns]
y=E.rotulo.values
def sub(e): d=T[T.experimento==e].copy(); return d
base=T[T.experimento=='E1'].iloc[0]

# Fig A: E2-E5 painel 2x2
fig,ax=plt.subplots(2,2,figsize=(7.0,4.4))
def lin(a,e,xl,title,log=False):
    d=sub(e); x=d.valor.astype(float).values
    for m,c,mk in [('AUROC',C[0],'o'),('AUPR',C[1],'s'),('F1',C[2],'^')]:
        a.plot(x,d[m],marker=mk,color=c,label=m)
    for xi,yi in zip(x,d.AUROC): a.annotate(f'{yi:.3f}',(xi,yi),xytext=(0,6),textcoords='offset points',ha='center',fontsize=6.5,color=INK)
    a.axhline(base.AUROC,color=GR,ls='--',lw=1); 
    if log: a.set_xscale('log',base=2)
    a.set_xticks(x); a.set_xticklabels([str(int(v)) for v in x]); a.minorticks_off()
    a.set_xlabel(xl); a.set_title(title,loc='left'); a.set_ylim(.72,.93)
lin(ax[0,0],'E2','imagens normais de treino (shots)','(a) E2: número de imagens',log=True)
lin(ax[0,1],'E3','K (patches na média do escore)','(b) E3: agregação top-K',log=True)
lin(ax[1,0],'E4','passo de treino (modelo E1)','(c) E4: checkpoint')
d=sub('E5'); d=d[~d.valor.isin(['média','desvio padrão'])]
xx=np.arange(len(d)); w=.26
for k,(m,c) in enumerate([('AUROC',C[0]),('AUPR',C[1]),('F1',C[2])]):
    b=ax[1,1].bar(xx+(k-1)*w,d[m],w-.03,color=c,label=m)
ax[1,1].set_xticks(xx); ax[1,1].set_xticklabels([f'semente {v}' for v in d.valor]); ax[1,1].set_ylim(.72,.93)
m5=T[(T.experimento=='E5')&(T.valor=='média')].iloc[0].AUROC; s5=T[(T.experimento=='E5')&(T.valor=='desvio padrão')].iloc[0].AUROC
ax[1,1].set_title(f'(d) E5: semente (AUROC {m5:.3f} ± {s5:.3f})',loc='left'); ax[1,1].grid(axis='x',visible=False)
for a in ax.flat: a.set_ylabel('métrica por imagem')
h,l=ax[0,0].get_legend_handles_labels(); h.append(plt.Line2D([],[],color=GR,ls='--',lw=1)); l.append('AUROC do E1 (0.842)')
fig.legend(h,l,loc='upper center',ncol=4,bbox_to_anchor=(.5,1.04))
fig.tight_layout(); fig.savefig(S+'/figuras/fig_ajustes.png'); plt.close()

# Fig B: ROC por shots + Fig C histogramas
fig,ax=plt.subplots(figsize=(3.4,2.9))
for i,s in enumerate([1,2,4,8]):
    sc=E[f'escore_{s}shot_seed42'].values; fpr,tpr,_=metrics.roc_curve(y,sc)
    ax.plot(fpr,tpr,color=C[i],lw=1.6,label=f'{s} shot{"s" if s>1 else ""} (AUROC {metrics.roc_auc_score(y,sc):.3f})')
ax.plot([0,1],[0,1],ls=':',color=GR,lw=1,label='acaso (0.500)')
ax.set_xlabel('taxa de falsos positivos'); ax.set_ylabel('taxa de verdadeiros positivos'); ax.set_aspect('equal')
ax.legend(loc='lower right',fontsize=6.5); fig.tight_layout(); fig.savefig(S+'/figuras/fig_roc.png'); plt.close()

fig,ax=plt.subplots(1,2,figsize=(3.5,2.3),sharey=True)
for a,s in zip(ax,[1,8]):
    sc=E[f'escore_{s}shot_seed42'].values; bins=np.linspace(sc.min(),sc.max(),28)
    a.hist(sc[y==0],bins,color=C[0],alpha=.75,label='sem fissura',edgecolor='white',lw=.4)
    a.hist(sc[y==1],bins,color=C[1],alpha=.75,label='com fissura',edgecolor='white',lw=.4)
    thr=T[(T.experimento=='E2')&(T.valor==str(s))].iloc[0].limiar; a.axvline(thr,color=INK,ls='--',lw=1)
    a.set_title(f'{s} shot{"s" if s>1 else ""}',loc='left'); a.set_xlabel('escore de anomalia')
ax[0].set_ylabel('nº de imagens'); ax[0].legend(fontsize=6.5,loc='upper right')
fig.tight_layout(); fig.savefig(S+'/figuras/fig_hist.png'); plt.close()

# Fig D: comparação MVTec x concreto
fig,ax=plt.subplots(figsize=(3.4,2.3))
sh=[1,2,4,8]; mv=[96.1,96.8,97.1,np.nan]; co=[100*sub('E2').set_index('valor').loc[str(s)].AUROC for s in sh]
xx=np.arange(4); w=.38
b1=ax.bar(xx-w/2,mv,w-.04,color=C[0],label='MVTec AD (Zhai et al., 2026)')
b2=ax.bar(xx+w/2,co,w-.04,color=C[1],label='Concreto, SDNET2018 (este trabalho)')
for bars in (b1,b2):
    for r in bars:
        if not np.isnan(r.get_height()): ax.annotate(f'{r.get_height():.1f}',(r.get_x()+r.get_width()/2,r.get_height()),xytext=(0,2),textcoords='offset points',ha='center',fontsize=6.5)
ax.text(3-w/2,76,'n/d',ha='center',fontsize=6.5,color=GR)
ax.set_xticks(xx); ax.set_xticklabels([f'{s} shot{"s" if s>1 else ""}' for s in sh]); ax.set_ylim(75,100); ax.set_ylabel('AUROC por imagem (%)')
ax.legend(fontsize=6.5,loc='upper center',bbox_to_anchor=(.5,1.22),ncol=1); ax.grid(axis='x',visible=False)
fig.tight_layout(); fig.savefig(S+'/figuras/fig_comparacao.png'); plt.close()

# bootstrap IC 95% AUROC (E2/E5)
rng=np.random.default_rng(0); out={}
for col in [c for c in E.columns if c.startswith('escore_')]:
    sc=E[col].values; bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(y),len(y))
        if len(set(y[i]))<2: continue
        bs.append(metrics.roc_auc_score(y[i],sc[i]))
    out[col]=(metrics.roc_auc_score(y,sc),*np.percentile(bs,[2.5,97.5]))
for k,v in out.items(): print(k, ' '.join(f'{x:.3f}' for x in v))
# paired: 8shot vs 1shot difference
a=E['escore_1shot_seed42'].values; b=E['escore_8shot_seed42'].values; ds=[]
for _ in range(2000):
    i=rng.integers(0,len(y),len(y)); ds.append(metrics.roc_auc_score(y[i],b[i])-metrics.roc_auc_score(y[i],a[i]))
print('diff 8-1', np.mean(ds), np.percentile(ds,[2.5,97.5]))

import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn import metrics
D=os.path.dirname(os.path.abspath(__file__)); os.makedirs(D+'/figuras',exist_ok=True)
E=pd.read_csv(D+'/escores_m3.csv'); y=E.rotulo.values; SH=[1,2,4,8]
C={'FoundAD':'#257de0','Memória (camada profunda)':'#f47230','Memória rasa (camada 6)':'#8e6bd1','Memória rotulada por patch':'#00b894',
   'Fusão memória + rotulada por patch':'#f2a600','Fusão FoundAD + rotulada por patch':'#d63c6b'}
INK='#2b2b2b'; GR='#9c9c9c'
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':8,'axes.edgecolor':GR,'axes.labelcolor':INK,
 'xtick.color':INK,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,
 'legend.frameon':False,'lines.linewidth':2,'lines.markersize':5,'savefig.dpi':300,'savefig.bbox':'tight'})
z=lambda v:(v-v.mean())/(v.std()+1e-8)
rng=np.random.default_rng(0); B=2000; N=len(y)
IDX=[rng.integers(0,N,N) for _ in range(B)]; IDX=[i for i in IDX if 0<y[i].sum()<N]
def ci(sc):
    a=np.array([metrics.roc_auc_score(y[i],sc[i]) for i in IDX]); return metrics.roc_auc_score(y,sc),*np.percentile(a,[2.5,97.5])
def pdiff(a,b):
    d=np.array([metrics.roc_auc_score(y[i],a[i])-metrics.roc_auc_score(y[i],b[i]) for i in IDX])
    return metrics.roc_auc_score(y,a)-metrics.roc_auc_score(y,b),*np.percentile(d,[2.5,97.5])
col=lambda m,s:E[f'{m} | {s}shot'].values
rows=[]
for s in SH:
    for m in ['FoundAD','Memória (camada profunda)','Memória rasa (camada 6)','Memória rotulada por patch','Fusão memória + rotulada por patch','Fusão FoundAD + rotulada por patch','Fusão FoundAD + memória rasa']:
        a,l,h=ci(col(m,s)); rows.append(dict(shots=s,metodo=m,AUROC=a,ic_inf=l,ic_sup=h))
IC=pd.DataFrame(rows); IC.to_csv(D+'/ic_bootstrap_m3_K10.csv',index=False)
print(IC.pivot(index='metodo',columns='shots',values='AUROC').round(3)); 
P=[]
pares=[('Memória rotulada por patch','Memória (camada profunda)'),('Memória rotulada por patch','FoundAD'),
       ('Memória rasa (camada 6)','Memória (camada profunda)'),
       ('Fusão FoundAD + memória rasa','FoundAD'),
       ('Fusão FoundAD + rotulada por patch','FoundAD'),
       ('Fusão memória + rotulada por patch','Memória rotulada por patch'),('Fusão memória + rotulada por patch','Memória (camada profunda)')]
for s in SH:
    for a,b in pares:
        d,l,h=pdiff(col(a,s),col(b,s)); P.append(dict(shots=s,a=a,b=b,dif=d,ic_inf=l,ic_sup=h,signif=(l>0) or (h<0)))
PD=pd.DataFrame(P); PD.to_csv(D+'/diferencas_pareadas_m3_K10.csv',index=False)
pd.set_option('display.width',250); print(PD.round(3).to_string())
# alpha sweeps
AL=np.linspace(0,1,21); SW=[]
for s in SH:
    fa,me,ro=col('FoundAD',s),col('Memória (camada profunda)',s),col('Memória rotulada por patch',s)
    for al in AL:
        SW.append(dict(shots=s,alpha=al,FA_RO=metrics.roc_auc_score(y,al*z(fa)+(1-al)*z(ro)),ME_RO=metrics.roc_auc_score(y,al*z(me)+(1-al)*z(ro))))
SW=pd.DataFrame(SW); SW.to_csv(D+'/varredura_alpha_m3.csv',index=False)
for s in SH:
    d=SW[SW.shots==s]; print(s,'FA+RO alpha*',d.alpha.iloc[d.FA_RO.argmax()],round(d.FA_RO.max(),4),' ME+RO alpha*',d.alpha.iloc[d.ME_RO.argmax()],round(d.ME_RO.max(),4))
# Fig 1: AUROC vs shots with CI
fig,a=plt.subplots(figsize=(3.5,3.2))
for m in ['FoundAD','Memória (camada profunda)','Memória rasa (camada 6)','Memória rotulada por patch','Fusão memória + rotulada por patch','Fusão FoundAD + rotulada por patch']:
    d=IC[IC.metodo==m]; ls='--' if m.startswith('Fusão') else '-'
    a.plot(d.shots,d.AUROC,'o'+ls,color=C[m],label=m.replace('Memória (camada profunda)','Memória (camada 10)').replace('Memória rasa (camada 6)','Memória rasa (bloco 7)'),lw=1.6,ms=3.5)
    a.fill_between(d.shots,d.ic_inf,d.ic_sup,color=C[m],alpha=.10,lw=0)
a.set_xscale('log',base=2); a.set_xticks(SH); a.set_xticklabels(SH); a.minorticks_off()
a.set_xlabel('imagens normais de treino'); a.set_ylabel('AUROC por imagem'); a.set_ylim(.80,1.0)
a.legend(fontsize=5.6,loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2); fig.tight_layout(); fig.savefig(D+'/figuras/fig_m3_metodos.png'); plt.close()
# Fig 2: diversity (spearman vs FoundAD and vs memory) from diversidade_m3.csv
DV=pd.read_csv(D+'/diversidade_m3.csv'); DV.columns=[c.replace('\\','') for c in DV.columns]; DV=DV[DV.K==10]
fig,axs=plt.subplots(1,2,figsize=(7.0,2.7))
pp=[('FoundAD × Memória (camada profunda)','FoundAD × memória (camada 10)','#f47230'),('FoundAD × Memória rasa (camada 6)','FoundAD × memória rasa','#8e6bd1'),('FoundAD × Memória rotulada por patch','FoundAD × rotulada por patch','#00b894'),('Memória (camada profunda) × Memória rotulada por patch','memória × rotulada por patch','#f2a600')]
w=.2
for j,(k,lab,c) in enumerate(pp):
    d=DV[DV.par==k].sort_values('shots'); x=np.arange(4)+(j-1.5)*w
    axs[0].bar(x,d.spearman,w,color=c,label=lab)
    axs[1].bar(x,d.FP_comuns/np.minimum(d.FP_a,d.FP_b),w,color=c)
for a,t in zip(axs,['correlação de Spearman','FP em comum / FP do método com menos FP']):
    a.set_xticks(range(4)); a.set_xticklabels([f'{s} img.' for s in SH]); a.set_title(t,fontsize=8); a.set_ylim(0,1.05)
fig.legend(*axs[0].get_legend_handles_labels(),fontsize=6.5,loc='lower center',ncol=4,bbox_to_anchor=(.5,-.06)); fig.tight_layout(rect=(0,.06,1,1)); fig.savefig(D+'/figuras/fig_m3_diversidade.png'); plt.close()
# Fig 3: ROC 1 shot
fig,a=plt.subplots(figsize=(3.3,3.0))
for m in ['FoundAD','Memória (camada profunda)','Memória rotulada por patch','Fusão memória + rotulada por patch']:
    sc=col(m,1); f,t,_=metrics.roc_curve(y,sc); a.plot(f,t,color=C[m],lw=1.5,label=f"{m.replace('Memória (camada profunda)','Memória (camada 10)')} ({metrics.roc_auc_score(y,sc):.3f})")
a.plot([0,1],[0,1],':',color=GR,lw=1); a.set_xlabel('taxa de falsos positivos'); a.set_ylabel('taxa de verdadeiros positivos'); a.legend(fontsize=5.8,loc='lower right')
fig.tight_layout(); fig.savefig(D+'/figuras/fig_m3_roc_1shot.png'); plt.close()

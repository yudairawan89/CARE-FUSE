import numpy as np,pandas as pd,json
from scipy.stats import beta
from sklearn.metrics import f1_score,roc_auc_score
rng=np.random.default_rng(1117)
d=pd.read_csv('out/predictions.csv.gz',float_precision='round_trip');cfg=json.load(open('out/lock.json'))
assert len(d)==4400 and d.group.nunique()==1100
modes=list(cfg['rules'])+['selected']
H=d[d.label==1];A=d[d.label==0];rows=[];stats=[]
def ci(k,n):
 return (float(beta.ppf(.025,k,n-k+1)) if k>0 else 0.,float(beta.ppf(.975,k+1,n-k)) if k<n else 1.)
def metrics(g,name,mode):
 p=g[mode+'_AI']==1;y=g.label==0
 tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum());tn=int((~p&~y).sum());fpr=fp/(fp+tn);r=tp/(tp+fn);lo,hi=ci(fp,fp+tn)
 return [name,mode,tp,fp,fn,tn,r,fpr,f1_score(y,p,average='macro'),roc_auc_score(y,g[mode]),lo,hi]
for m in modes:
 rows.append(metrics(d,'all',m))
 for v,g in A.groupby('variant'):rows.append(metrics(pd.concat([H,g]),v,m))
rates=pd.DataFrame(rows,columns='condition mode TP FP FN TN Recall FPR MacroF1 AUROC FPR_CI_low FPR_CI_high'.split())
rates.to_csv('out/metrics.csv',index=False)
s=rates[rates.condition!='all'].groupby('mode').agg(worstRecall=('Recall','min'),meanRecall=('Recall','mean'),meanBalancedF1=('MacroF1','mean')).reset_index()
s.to_csv('out/summary.csv',index=False)
# Cluster bootstrap: each source has one human and three positive conditions.
V=['generation','mix','polish']
def arr(m):
 a=d.pivot(index='group',columns='variant',values=m+'_AI')
 return a[['human',*V]].to_numpy(dtype=np.int8)
primary=arr('CARE')
for b in ('ERM','prior_blend'):
 q=arr(b);u,c=np.unique(np.column_stack([primary,q]),axis=0,return_counts=True)
 sim=rng.multinomial(c.sum(),c/c.sum(),size=20000)@u/c.sum()
 p=sim[:,:4];r=sim[:,4:];delta=np.column_stack([p[:,1:].min(1)-r[:,1:].min(1),p[:,1:].mean(1)-r[:,1:].mean(1),p[:,0]-r[:,0]])
 obs=[primary[:,1:].mean(0).min()-q[:,1:].mean(0).min(),primary[:,1:].mean()-q[:,1:].mean(),primary[:,0].mean()-q[:,0].mean()]
 for j,name in enumerate(['worstRecall','meanRecall','FPR']):
  z=delta[:,j];stats.append([b,name,obs[j],*np.quantile(z,[.025,.975,.025/4,1-.025/4])])
pd.DataFrame(stats,columns=['comparator','metric','diff','low','high','adjLow','adjHigh']).to_csv('out/intervals.csv',index=False)
print(rates.query('condition=="all"').to_string(index=False),flush=True);print(s.to_string(index=False),flush=True)

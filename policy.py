from model import *
from scipy.stats import binom
ALPHA=.01;DELTA=.05
def risk_cut(z,alpha=ALPHA,delta=DELTA):
 n=len(z);ok=np.flatnonzero(binom.cdf(np.arange(n),n,alpha)<=delta)
 if not len(ok):return float('inf'),-1
 k=int(ok[-1]);return float(np.sort(np.asarray(z))[::-1][k]),k
def extra(d,k,s):
 for name in ('tfidf','roberta'):
  p=Path('out/'+k+'_'+name+'.csv.gz')
  if not p.exists():continue
  u=pd.read_csv(p,float_precision='round_trip');assert (u.text_sha256==d.text_sha256).all();s[name]=u[name]
 return s
def fit():
 # Model selection on explicitly designated development only. No calibration or test scores used.
 dev,x=both('caredev','scidev');s=score(dev,x);r=[]
 for name in ['CARE','CARE_blend']:
  quality=[]
  for corpus,i in dev.groupby('corpus').indices.items():
   d=dev.iloc[i].copy();z=s[name].iloc[i].to_numpy();h=d.label==1
   t=float(np.sort(z[h])[::-1][int(.02*h.sum())]);d['AI']=(z>t).astype(int)
   rates=d[d.label==0].groupby('variant').AI.mean();q=.7*rates.min()+.3*rates.mean();quality.append(q)
   r.append([name,corpus,t,float(rates.min()),float(rates.mean()),float(d.AI[h].mean()),float(q)])
  print(name,'development',np.mean(quality),flush=True)
 a=pd.DataFrame(r,columns=['mode','corpus','threshold','worstRecall','meanRecall','FPR','criterion']);a.to_csv('out/development.csv',index=False)
 z=a.groupby('mode').criterion.mean();selected='CARE_blend' if z.CARE_blend>z.CARE else 'CARE'
 # Lock score choice before risk calibration.
 Path('out/selection.json').write_text(json.dumps({'selected':selected,'criterion':z.to_dict(),'model_hashes':hashes()},indent=2))
 d,x=load('carecal');assert (d.label==1).all() and d.group.nunique()==1200
 s=extra(d,'carecal',score(d,x));rules={}
 for m in s:
  t,k=risk_cut(s[m]);rules[m]={'threshold':t,'k':k,'bound':float(binom.cdf(k,len(d),ALPHA))}
  d[m+'_AI']=(s[m]>t).astype(int);assert d[m+'_AI'].sum()<=k
  print(m,'risk threshold',t,'k',k,'FP',d[m+'_AI'].sum(),flush=True)
 d['selected_AI']=d[selected+'_AI'];s['selected']=s[selected];pd.concat([d.rename(columns={q:"upstream_"+q for q in d.columns.intersection(s.columns)}),s],axis=1).to_csv('out/calibration.csv.gz',index=False)
 cfg={'hashes':hashes(),'selected':selected,'rules':rules,'alpha':ALPHA,'delta':DELTA}
 cfg['extra_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('out').glob('carecal_*.csv.gz')}
 Path('out/lock.json').write_text(json.dumps(cfg,indent=2))
def test():
 cfg=json.load(open('out/lock.json'));assert cfg['hashes']==hashes()
 assert all(hashlib.sha256((Path('out')/p).read_bytes()).hexdigest()==h for p,h in cfg['extra_hashes'].items())
 d,x=load('caretest');s=extra(d,'caretest',score(d,x))
 for k in ('carefit','scifit','caredev','scidev','carecal'):
  f,_=load(k);assert not set(f.group)&set(d.group) and not set(f.text_sha256)&set(d.text_sha256)
 assert set(s)==set(cfg['rules'])
 for m,t in cfg['rules'].items():d[m+'_AI']=(s[m]>t['threshold']).astype(int)
 m=cfg['selected'];d['selected_AI']=d[m+'_AI'];s['selected']=s[m];pd.concat([d.rename(columns={q:"upstream_"+q for q in d.columns.intersection(s.columns)}),s],axis=1).to_csv('out/predictions.csv.gz',index=False)
if __name__=='__main__':fit() if sys.argv[1]=='fit' else test()

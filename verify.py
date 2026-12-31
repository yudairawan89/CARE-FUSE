from model import *
from scipy.stats import binom
from sklearn.metrics import confusion_matrix
q=json.load(open('out/lock.json'));assert q['hashes']==hashes()
d,x=load('caretest');c,z=load('carecal');fit,_=both('carefit','scifit');dev,_=both('caredev','scidev')
assert len(d)==4400 and len(c)==1200 and len(fit)==6640 and len(dev)==3620
assert d.group.nunique()==1100 and c.group.nunique()==1200 and c.label.eq(1).all()
assert d.groupby('group').size().eq(4).all() and d.text_sha256.is_unique
for a,b in [(d,c),(d,fit),(d,dev),(c,fit),(c,dev),(fit,dev)]:
 assert not set(a.group)&set(b.group) and not set(a.text_sha256)&set(b.text_sha256)
log=Path('out/training.log').read_text().splitlines()[1:];assert len(log)==150 and len(list(Path('out').glob('*.pt')))==30
for s in seeds:
 for m in modes:assert [int(l.split()[2]) for l in log if l.startswith(f'{s} {m} ')]==list(range(1,11))
p=pd.read_csv('out/predictions.csv.gz',float_precision='round_trip');cal=pd.read_csv('out/calibration.csv.gz',float_precision='round_trip')
assert (p.text_sha256==d.text_sha256).all() and (cal.text_sha256==c.text_sha256).all()
for m,r in q['rules'].items():
 t=r['threshold'];k=r['k'];assert binom.cdf(k,1200,.01)<=.05 and binom.cdf(k+1,1200,.01)>.05
 assert np.array_equal(p[m+'_AI'],p[m]>t) and np.array_equal(cal[m+'_AI'],cal[m]>t) and cal[m+'_AI'].sum()<=k
 assert t==np.sort(cal[m].to_numpy())[::-1][k]
assert np.array_equal(p.selected_AI,p[q['selected']+'_AI'])
t=pd.read_csv('out/metrics.csv')
for r in t.itertuples():
 g=p if r.condition=='all' else p[(p.label==1)|(p.variant==r.condition)]
 tn,fp,fn,tp=confusion_matrix(1-g.label,g[r.mode+'_AI'],labels=[0,1]).ravel();assert [tn,fp,fn,tp]==[r.TN,r.FP,r.FN,r.TP]
print('PASS 150 epochs, 30 neural checkpoints, disjoint fit/dev/cal/test, risk certificate and all',len(t),'confusion matrices; 4400 new test rows')

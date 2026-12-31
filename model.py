import numpy as np,pandas as pd,torch,sys,json,hashlib,joblib
from pathlib import Path
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
torch.set_num_threads(1)
modes=['CARE','noTail','noGroup','ERM','static'];seeds=[1121,1122,1123]
cols=['FullStack','lex','shape','XGen','Control','CX','AB','Aux']
def load(k):
 d=pd.read_csv('inputs/'+k+'.csv.gz',keep_default_na=False,float_precision='round_trip')
 x=np.load('inputs/'+k+'.npy');return d,x
def both(k,l):
 d,x=load(k);e,z=load(l);return pd.concat([d,e],ignore_index=True),np.vstack([x,z])
def matrix(d,x):
 z=np.clip(-d[cols].to_numpy(dtype='float32'),-10,10)
 a=np.column_stack([x,z/4,np.clip(d.base,-12,12)/4]).astype(np.float32)
 return torch.tensor(a),torch.tensor(z)
class Net(nn.Module):
 def __init__(self,n):
  super().__init__();self.h=nn.Sequential(nn.Dropout(.15),nn.Linear(n,64),nn.LayerNorm(64),nn.GELU(),nn.Dropout(.20),nn.Linear(64,32),nn.GELU())
  self.gate=nn.Linear(32,8);self.res=nn.Linear(32,1);self.static=nn.Parameter(torch.zeros(8))
 def forward(self,a,z,static):
  h=self.h(a);g=self.static if static else self.gate(h)
  return (g.softmax(-1)*z).sum(-1)+self.res(h).flatten()
def code(x):return torch.tensor(pd.factorize(x,sort=True)[0]).long()
def train():
 d,x=both('carefit','scifit');a,z=matrix(d,x);y=torch.tensor((1-d.label).values,dtype=torch.float32);c=code(d.corpus);fam=code(d.family)
 g=code(d.corpus+'|'+d.variant);G=int(g.max())+1;posgroups=sorted(set(g[y==1].tolist()))
 inds=[torch.tensor(i) for i in d.groupby('family',sort=True).indices.values()]
 w=torch.zeros(len(y))
 for j in c.unique():
  for u in (0,1):
   mask=(c==j)&(y==u);w[mask]=len(y)/(4*mask.sum())
 print('fit',len(y),'families',len(inds),'positive groups',len(posgroups),flush=True)
 for seed in seeds:
  for mode in modes:
   torch.manual_seed(seed);rng=np.random.default_rng(seed);net=Net(a.size(1));opt=torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.018)
   ema=torch.full((G,),.5);q=torch.ones(G)
   for ep in range(10):
    net.train();losses=[];pairs=0;tailpairs=0
    if ep==7:opt.param_groups[0]['lr']*=.5
    for batch in np.array_split(rng.permutation(len(inds)),max(1,int(np.ceil(len(inds)/36)))):
     i=torch.cat([inds[j] for j in batch]);p=net(a[i],z[i],mode=='static');u=F.binary_cross_entropy_with_logits(p,y[i],reduction='none')
     weight=w[i].clone()
     if mode not in ('ERM','noGroup'):weight[y[i]==1]*=q[g[i][y[i]==1]]
     loss=(u*weight).mean()
     # Matched-source ranking; only origin label and family used, never as inference features.
     if mode!='ERM':
      pair=(fam[i,None]==fam[i])&(y[i,None]>y[i])
      if pair.any():loss+=.15*F.softplus(1-(p[:,None]-p)[pair]).mean();pairs+=int(pair.sum())
     # A positive is compared against the empirically hardest humans from its own corpus.
     tail=torch.zeros_like(p)
     if mode not in ('ERM','noTail'):
      for j in c.unique():
       h=(c[i]==j)&(y[i]==0);ai=(c[i]==j)&(y[i]==1)
       if h.any() and ai.any():
        top=p[h].topk(max(1,int(np.ceil(.10*int(h.sum()))))).values
        term=F.softplus(1-(p[ai,None]-top)).mean(1);tail[ai]=term;tailpairs+=int(ai.sum()*len(top))
      loss+=.45*(tail[y[i]==1]*weight[y[i]==1]).mean()
     if mode not in ('ERM','noGroup'):
      with torch.no_grad():
       for j in posgroups:
        m=(g[i]==j)&(y[i]==1)
        if m.any():ema[j]=.85*ema[j]+.15*(u[m]+(.45*tail[m] if mode!='noTail' else 0)).mean()
       q[posgroups]=torch.softmax(1.5*ema[posgroups],0)*len(posgroups)
     opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();losses.append(float(loss.detach()))
    print(seed,mode,ep+1,round(np.mean(losses),6),pairs,tailpairs,round(float(q.max()),5),flush=True)
    if ep in (4,9):torch.save(net.state_dict(),f'out/{mode}_{seed}_{ep}.pt')
 u=a.numpy();sc=StandardScaler().fit(u)
 lr=LogisticRegression(C=.06,max_iter=500,random_state=1121).fit(sc.transform(u),y.numpy(),sample_weight=w.numpy())
 tree=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=23,min_samples_leaf=28,l2_regularization=4,learning_rate=.065,early_stopping=False,random_state=1121).fit(u,y.numpy(),sample_weight=w.numpy())
 joblib.dump((sc,lr),'out/logistic.joblib',compress=3);joblib.dump(tree,'out/tree.joblib',compress=3)
@torch.no_grad()
def score(d,x):
 a,z=matrix(d,x);res={}
 for m in modes:
  net=Net(a.shape[1]).eval();q=[]
  for seed in seeds:
   for ep in (4,9):
    net.load_state_dict(torch.load(f'out/{m}_{seed}_{ep}.pt',weights_only=True));q.append(net(a,z,m=='static').numpy())
  res[m]=np.mean(q,axis=0,dtype=np.float64)
 sc,lr=joblib.load('out/logistic.joblib');res['logistic']=lr.decision_function(sc.transform(a.numpy()))
 res['tree']=joblib.load('out/tree.joblib').decision_function(a.numpy())
 res.update(prior_blend=d.prior_blend.to_numpy(),prior_neural=d.prior_neural.to_numpy(),prior_tree=d.prior_tree.to_numpy(),stage2=d.base.to_numpy(),XGen=-d.XGen.to_numpy(),FullStack=-d.FullStack.to_numpy())
 res['CARE_blend']=.5*res['CARE']+.5*res['tree'] # prespecified secondary
 return pd.DataFrame(res)
def hashes():
 files=[Path('plan.json'),Path('model.py'),Path('policy.py'),*Path('out').glob('*.pt'),*Path('out').glob('*.joblib')]
 return {str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)}
if __name__=='__main__':train()

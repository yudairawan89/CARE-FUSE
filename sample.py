from common import *
from collections import Counter
p=Path('public/cheat')
files=['init','chatgpt-generation','chatgpt-polish','chatgpt-fusion']
R=[list(map(json.loads,open(p/(f+'.jsonl')))) for f in files]
for f,x in zip(files,R):print(f,len(x),len({r['id'] for r in x}),flush=True)
D=[{r['id']:r for r in x} for x in R]
keys=sorted(set.intersection(*(set(d) for d in D)))
rng=np.random.default_rng(73931);rng.shuffle(keys)
used=set()
for f in list(Path('cache').glob('*.csv.gz'))+list(Path('../run/cache').glob('*.csv.gz')):
 d=pd.read_csv(f,usecols=lambda c:c=='text_sha256')
 if 'text_sha256'in d:used.update(d.text_sha256)
parts=[];dropped=Counter()
for k in keys:
 r=[d[k] for d in D]
 if len({x['title'] for x in r})!=1:dropped['title']+=1;continue
 t=[x['abstract'] for x in r]
 if any(not isinstance(x,str) or len(x.strip())<60 for x in t):dropped['short']+=1;continue
 h=[sha(v) for v in t]
 if len(set(h))!=4 or used&set(h):dropped['exact']+=1;continue
 used.update(h)
 parts.append((k,t,h))
print('complete',len(keys),'eligible',len(parts),'excluded',dict(dropped),flush=True)
assert len(parts)>=3300
# Random within a common population of eligible complete source groups.
spec=[('carefit',700),('caredev',300),('carecal',1200),('caretest',1100)]
start=0
for name,n in spec:
 rows=[]
 for k,t,h in parts[start:start+n]:
  for j,(variant,txt,hs) in enumerate(zip(['human','generation','polish','mix'],t,h)):
   if name=='carecal' and j:continue
   rows.append([name,'CHEAT:'+k,'scientific_ieee',variant,'human' if j==0 else 'ChatGPT',int(j==0),hs,txt,name,k+':'+variant])
 d=pd.DataFrame(rows,columns=['split','group','domain','variant','generator','label','text_sha256','text','corpus','source'])
 d.to_csv('cache/'+name+'.csv.gz',index=False);d.drop(columns='text').to_csv('care/out/'+name+'_ids.csv.gz',index=False)
 print(name,len(d),d.group.nunique(),flush=True);start+=n

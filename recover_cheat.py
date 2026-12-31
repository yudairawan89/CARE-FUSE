"""Recover selected raw CHEAT text from pinned public source files and exact IDs."""
from pathlib import Path
import pandas as pd, json, hashlib, unicodedata, urllib.request
root=Path('../public/cheat');root.mkdir(parents=True,exist_ok=True)
cache=Path('../cache');cache.mkdir(parents=True,exist_ok=True)
cfg=json.load(open('sources.json'))
def check(p,expected):
 return p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==expected
for name,digest in cfg['files'].items():
 p=root/name
 if not check(p,digest):
  url=f"https://raw.githubusercontent.com/botianzhe/CHEAT/{cfg['commit']}/data/ieee-{name}"
  urllib.request.urlretrieve(url,p)
 assert check(p,digest),p
source=dict(zip(['human','generation','polish','mix'],cfg['files']))
data={k:{r['id']:r['abstract'] for r in map(json.loads,open(root/f))} for k,f in source.items()}
def sha(t):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',t).casefold().split()).encode()).hexdigest()
frames=[]
for k in ['carefit','caredev','carecal','caretest']:
 d=pd.read_csv('out/'+k+'_ids.csv.gz',keep_default_na=False,dtype={'group':str})
 d['text']=[data[r.variant][r.group.removeprefix('CHEAT:')] for r in d.itertuples()]
 assert d.text.map(sha).equals(d.text_sha256)
 d.to_csv(cache/(k+'.csv.gz'),index=False);frames.append(d)
 print(k,len(d),'PASS text hashes')
pd.concat(frames,ignore_index=True).to_csv(cache/'careall.csv.gz',index=False)

"""Reconstruct the exact SciDet text rows for private research from pinned sources."""
import argparse,hashlib,json,unicodedata,urllib.request
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--source-dir',default='../public/scidet');p.add_argument('--output-dir',default='../cache');a=p.parse_args()
src=Path(a.source_dir);src.mkdir(parents=True,exist_ok=True)
out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
cfg=json.load(open('sources.json'))
checks={'human':'aa2185b19f2f5f36c82e5301d6419e1626ea3109ffde094c99b07bc0c6f3f3b9','ai':'6924cfd729fd0e7ba45c6b4d7b27a7e5bcda1847b12e2ef9568b45a3bf931416','ai-attack':'75591ffe1f92926615dfd2ef76e1a7738ceef4c43180e200fe80efc72c18422d'}
def sha(t):return hashlib.sha256(' '.join(unicodedata.normalize('NFKC',t).casefold().split()).encode()).hexdigest()
rows={}
for k,h in checks.items():
 f=src/(k+'.parquet')
 if not f.exists():urllib.request.urlretrieve(f"{cfg['SciDet']}/resolve/{cfg['revision']}/data/{k}.parquet",f)
 assert hashlib.sha256(f.read_bytes()).hexdigest()==h,f
 d=pd.read_parquet(f,columns=['id','text']);rows.update(zip(d.id,d.text))
m=pd.read_csv('dataset/manifest.csv.gz',keep_default_na=False)
for k,target in [('scifit','sciconfirm'),('scidev','scinew')]:
 d=m[m.input_file.eq(k)].sort_values('row_index').copy()
 d['text']=d.source.map(rows)
 assert d.text.notna().all()
 assert d.text.map(sha).eq(d.text_sha256).all()
 d.to_csv(out/(target+'.csv.gz'),index=False)
 print(k,len(d),'PASS exact source text hashes')

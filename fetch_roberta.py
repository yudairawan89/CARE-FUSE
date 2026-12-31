"""Download the exact public HC3 checkpoint revision; no data is uploaded."""
from pathlib import Path
import json, hashlib, urllib.request
cfg=json.load(open('sources.json'));digests=json.load(open('roberta_sha256.json'))
p=Path('roberta');p.mkdir(exist_ok=True)
for name,digest in digests.items():
 f=p/name
 if not (f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==digest):
  urllib.request.urlretrieve(f"{cfg['frozen_baseline']}/resolve/{cfg['baseline_revision']}/{name}",f)
 assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,name
 print(name,'PASS')

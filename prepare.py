"""Frozen score extraction; run from cross/care after upstream scores exist."""
import os,sys,importlib.util,json,joblib
import pandas as pd,numpy as np
from pathlib import Path
ROOT=Path.cwd()
def mod(name,p):
 s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=mod('prev',ROOT.parent/'adaptive/stage2/model.py')
acad=mod('acad',ROOT.parent/'adaptive/stage3/academic/model.py')
def prep():
 p=Path('../');d=pd.read_csv(p/'out/careall_scores.csv.gz',keep_default_na=False,float_precision='round_trip');r=pd.read_csv(p/'cache/careall.csv.gz',keep_default_na=False)
 assert (d.text_sha256==r.text_sha256).all() and (d.label==r.label).all()
 d['split']=r.split;d['route']='DetectRL';d['ref']=((d.FullStack<-.638103675070247)|(d.CX<-.9355742676804447)).astype(int)
 assert np.array_equal(d.ref,d.guard_CX)
 x=np.load(p/'cache/careall_style.npy');sh=np.fromfile(p/'cache/careall.ext',np.float32).reshape(len(x),-1);z=np.load(p/'cache/careall_emb.npy')
 raw=np.column_stack([x,sh,z.mean(1),np.abs(z[:,0]-z[:,1])])
 sc,pca=joblib.load(p/'adaptive/out/proj.joblib');a=np.clip(sc.transform(raw),-5,5)
 x=np.column_stack([a[:,:258],np.clip(pca.transform(a[:,258:]),-5,5)]).astype('float32')
 os.chdir(ROOT.parent/'adaptive/stage2')
 try:
  cfg=json.load(open('out/lock.json'));assert cfg['hashes']==old.hashes();s=old.scores(d,x)
 finally:os.chdir(ROOT)
 d['base']=.7*s.full+.3*s.tree-cfg['rules']['full'];d['base_AI']=(d.base>0).astype(int)
 os.chdir(ROOT.parent/'adaptive/stage3/academic')
 try:
  cfg=json.load(open('out/lock.json'));assert cfg['hashes']==acad.hashes();s=acad.score(d,x)
 finally:os.chdir(ROOT)
 d['prior_blend']=s.blend;d['prior_neural']=s.full;d['prior_tree']=s.tree
 d['corpus']='CHEAT';d['family']=d.group
 cols='split route corpus domain group family variant generator label text_sha256 FullStack lex shape XGen Control CX AB Aux ref base base_AI prior_blend prior_neural prior_tree'.split()
 for k,g in d.groupby('split',sort=False):
  # Dev-only train reads fit/dev. Cal and test files stay separate until lock.
  g[cols].to_csv('inputs/'+k+'.csv.gz',index=False);np.save('inputs/'+k+'.npy',x[g.index])
  print(k,len(g),flush=True)
 # Prior academic datasets used only as development.
 for k,fn in [('scifit','../adaptive/stage3/inputs/sciconfirm'),('scidev','../adaptive/stage3/academic/inputs/scinew')]:
  d=pd.read_csv(fn+'.csv.gz',keep_default_na=False,float_precision='round_trip');x=np.load(fn+'.npy')
  d['split']=k;d['corpus']='SciDet';d['family']=d.human_id
  os.chdir(ROOT.parent/'adaptive/stage3/academic')
  try:s=acad.score(d,x)
  finally:os.chdir(ROOT)
  d['prior_blend']=s.blend;d['prior_neural']=s.full;d['prior_tree']=s.tree
  d[cols].to_csv('inputs/'+k+'.csv.gz',index=False);np.save('inputs/'+k+'.npy',x)
  print(k,len(d),flush=True)
if __name__=='__main__':prep()

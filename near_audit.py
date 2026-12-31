from pathlib import Path
import pandas as pd,subprocess,os,json
p=Path('../cache');q=Path('../../run/cache')
tests={'caretest'}
dev=[]
for f in sorted(list(p.glob('*.csv.gz'))+list(q.glob('*.csv.gz'))):
 k=f.name.split('.')[0]
 if k in tests or k=="careall":continue
 d=pd.read_csv(f,usecols=lambda c:c in ['text','text_sha256','group','generator'])
 if 'text'not in d or 'text_sha256'not in d:continue
 d['file']=str(f);dev.append(d)
d=pd.concat(dev,ignore_index=True).drop_duplicates('text_sha256').reset_index(drop=True)
e=pd.concat([pd.read_csv(p/(k+'.csv.gz')).assign(split=k) for k in sorted(tests)],ignore_index=True)
assert not set(e.text_sha256)&set(d.text_sha256)
def write(d,p):
 with open(p,'w') as f:
  for t in d.text:f.write(str(t).replace('\r',' ').replace('\n',' ')+'\n')
write(d,'near_dev.tmp');write(e,'near_test.tmp')
subprocess.run(['g++','-O3','-std=c++17','near.cpp','-o','near_bin'],check=True)
with open('near_hits.tmp','w') as f:subprocess.run(['./near_bin','near_dev.tmp','near_test.tmp'],stdout=f,check=True)
rows=[]
for l in open('near_hits.tmp'):
 i,j,s=l.strip().split(',');a=e.iloc[int(i)];b=d.iloc[int(j)]
 rows.append([a.split,a.group,a.text_sha256,b.file,b.text_sha256,float(s)])
out=pd.DataFrame(rows,columns=['split','test_group','test_hash','previous_file','previous_hash','jaccard'])
out.to_csv('out/near_hits.csv',index=False)
print('unique prior texts',len(d),'test',len(e),'hits',len(out),'affected groups',out.groupby('split').test_group.nunique().to_dict(),flush=True)
for f in ['near_dev.tmp','near_test.tmp','near_hits.tmp','near_bin']:os.remove(f)

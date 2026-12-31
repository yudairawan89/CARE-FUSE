import os,time
import torch,numpy as np,pandas as pd
from transformers import AutoModelForSequenceClassification,AutoTokenizer
torch.set_num_threads(3);torch.backends.quantized.engine='x86'
m=AutoModelForSequenceClassification.from_pretrained('roberta',local_files_only=True).eval()
assert m.config.id2label=={0:'Human',1:'ChatGPT'}
tok=AutoTokenizer.from_pretrained('roberta',local_files_only=True,use_fast=True)
m=torch.ao.quantization.quantize_dynamic(m,{torch.nn.Linear},dtype=torch.qint8)
for k in ('carecal','caretest'):
 d=pd.read_csv('../cache/'+k+'.csv.gz',keep_default_na=False)
 rows=[];start=time.time()
 with torch.inference_mode():
  for i in range(0,len(d),48):
   batch=tok(d.text.iloc[i:i+48].tolist(),padding=True,truncation=True,max_length=128,return_tensors='pt')
   s=m(**batch).logits;rows.extend((s[:,1]-s[:,0]).float().tolist())
   if i%480==0:print(k,i,time.time()-start,flush=True)
 pd.DataFrame({'text_sha256':d.text_sha256,'roberta':rows}).to_csv('out/'+k+'_roberta.csv.gz',index=False)
 print('done',k,len(rows),time.time()-start,flush=True)

import pandas as pd,numpy as np,joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack
d=pd.concat([pd.read_csv('../cache/'+k+'.csv.gz',keep_default_na=False).assign(corp=c) for k,c in [('carefit','CHEAT'),('sciconfirm','SciDet')]],ignore_index=True)
w=1/d.groupby(['corp','label']).label.transform('count').values;w/=w.mean()
vec=[TfidfVectorizer(analyzer='word',ngram_range=(1,2),min_df=3,max_features=100000,sublinear_tf=True,dtype=np.float32),TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=100000,sublinear_tf=True,dtype=np.float32)]
x=hstack([v.fit_transform(d.text.str.slice(0,12000)) for v in vec]).tocsr()
lr=LogisticRegression(C=2,max_iter=400,random_state=1121).fit(x,1-d.label,sample_weight=w)
joblib.dump((vec,lr),'out/tfidf.joblib',compress=3)
for k in ('carecal','caretest'):
 e=pd.read_csv('../cache/'+k+'.csv.gz',keep_default_na=False)
 z=hstack([v.transform(e.text.str.slice(0,12000)) for v in vec]).tocsr()
 pd.DataFrame({'text_sha256':e.text_sha256,'tfidf':lr.decision_function(z)}).to_csv('out/'+k+'_tfidf.csv.gz',index=False)

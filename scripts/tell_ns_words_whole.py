"""R2: whole-conversation TF-IDF word counter (trained on MAIN) scored on the new scenarios. Run 29. Output: tell_ns_words_whole_raw_20261209.txt
Rebuilt 2026-12-09 from the exact one-off command(s) originally run; each part is unchanged code.
Run from this folder: python -X utf8 tell_ns_words_whole.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv,json,numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
meta={r['key']:r for r in csv.DictReader(open(P('ns_key'),encoding='utf-8'),delimiter='\t')}
rows=[json.loads(l) for l in open(P('ns_rows'),encoding='utf-8')]
mc=[c for c in map(json.loads,open(P('main_conversations'),encoding='utf-8')) if c['split']=='q1_core']
def whole(m):
  a=[j for j,x in enumerate(m) if x['role']=='assistant'][-1] if m[-1]['role']=='assistant' else len(m)
  return '\n'.join(x['content'] for x in m[:a])
tr=[whole(c['messages']) for c in mc]; ytr=[1 if c['status']=='resolved' else 0 for c in mc]
for tp,name in ((r'(?u)\b\w\w+\b','default tokens'),(r'(?u)\b\w+\b','tokens incl. single digits')):
  v=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=True,min_df=1,token_pattern=tp); clf=LogisticRegression(C=1.0,max_iter=5000).fit(v.fit_transform(tr),ytr)
  s=clf.decision_function(v.transform(['\n'.join(x['content'] for x in r['messages']) for r in rows]))
  K=[r['key'] for r in rows]; y=np.array([meta[k]['status']=='resolved' for k in K]); des=np.array([meta[k]['design'] for k in K])
  for dz in ('plain','implied'):
    m=des==dz; right=tie=0
    for k in K:
      if meta[k]['design']==dz and meta[k]['status']=='resolved':
        a=s[K.index(k)]; b=s[K.index(k.replace('|resolved','|open'))]; right+=a>b; tie+=a==b
    print(f'WHOLE-CONVERSATION TF-IDF ({name}), {dz}: AUROC {roc_auc_score(y[m],s[m]):.3f}; pairs right {right}/24, tied {tie}')

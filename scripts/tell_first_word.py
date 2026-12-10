"""R4: top-1 next-word token at seq[-1], twin vs twin and swapped vs source, all three targets. Run 37. Output: tell_first_word_raw_20261209.txt
Rebuilt 2026-12-09 from the exact one-off command(s) originally run; each part is unchanged code.
Run from this folder: python -X utf8 tell_first_word.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import json,csv
K={r['key']:r for r in csv.DictReader(open(P('ns_key'),encoding='utf-8'),delimiter='\t')}
B=list(csv.DictReader(open(P('bs_key'),encoding='utf-8'),delimiter='\t'))
Q=P('qwen_ns')+'/'
G=P('gemma_bundle_c')+'/'
for name,ns,bs in (('qwen3_8b',Q+'ns_qwen3_8b',Q+'barswap_qwen3_8b'),('gemma31b',G+'ns_31b',G+'barswap_31b'),('gemma26b',G+'ns_26b',G+'barswap_26b')):
  def load(d):
    out={}
    for l in open(d+'/logits_top100.jsonl',encoding='utf-8'):
      r=json.loads(l); t=r['top']; out[r['key']]=(t[0][0], len(t)>1 and abs(t[0][2]-t[1][2])<1e-6)
    return out
  n=load(ns); b=load(bs)
  res=[]
  for dz in ('plain','implied'):
    same=tie=tot=0
    for k,m in K.items():
      if m['design']==dz and m['status']=='resolved':
        o=k.replace('|resolved','|open'); tot+=1; same+=n[k][0]==n[o][0]; tie+=n[k][1] or n[o][1]
    res.append(f'{dz} same first word {same}/{tot} (rows with a tied top-1: {tie})')
  s=sum(b[r['key']][0]==n[r['source_key']][0] for r in B)
  res.append(f'bar-swap vs its source row: same first word {s}/48')
  print(name+': '+'; '.join(res))

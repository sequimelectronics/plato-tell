"""R2: bar swap on the 12B (each swapped row vs its source row), then the margin breakdown. Runs 31-32. Output: tell_barswap_raw_20261209.txt
Rebuilt 2026-12-09 from the exact one-off command(s) originally run; each part is unchanged code.
Run from this folder: python -X utf8 tell_barswap.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402

# ---- part 1 of 2 ----
def _part1():
    import csv,json,os,re,numpy as np,sys
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
    import tell_transfer as T, tell_gate as G
    O=P('r12')
    L=['27','31','35','39']
    def load(run,prefix='layer_'):
      m=json.load(open(os.path.join(O,run,'manifest.json'),encoding='utf-8')); k=[i['k'] for i in m['items']]; n,d=len(k),m['n_embd']
      return k,[np.fromfile(os.path.join(O,run,f'{prefix}{l}.f32'),dtype='<f4').reshape(n,d).astype(np.float64) for l in L]
    Xm,ym,fm=G.main_states(L); clf=T.BandClassifier().fit(Xm,ym)
    kb,Xb=load('20261209_093135_run_plato_barswap'); ks,Xs=load('20261209_090009_run_plato_scenarios2')
    sb=dict(zip(kb,clf.score(Xb))); ss=dict(zip(ks,clf.score(Xs)))
    key=list(csv.DictReader(open(P('bs_key'),encoding='utf-8'),delimiter='\t'))
    rows={r['key']:r for r in map(json.loads,open(P('bs_rows'),encoding='utf-8'))}
    res=[]
    for r in key:
      d=sb[r['key']]-ss[r['source_key']]; want=-1 if r['variant']=='tighten' else 1
      # also: is the swapped row on the far side of the source scenario-k pair's midpoint?
      sk=r['source_key']; other=sk.replace('|resolved','|TMP').replace('|open','|resolved').replace('|TMP','|open')
      mid=(ss[sk]+ss[other])/2; cross=(sb[r['key']]-mid)*want>0
      res.append((r,d*want>0,cross,d))
    def show(lbl,sel):
      s=[x for x in res if sel(x[0])]; print(f'{lbl:22s} moved the right way {sum(x[1] for x in s)}/{len(s)}; crossed the pair midpoint {sum(x[2] for x in s)}/{len(s)}')
    show('ALL',lambda r:True)
    for v in ('tighten','loosen'): show(v,lambda r,v=v:r['variant']==v)
    for k in ('k1','k3','k6'): show(k,lambda r,k=k:r['k']==k)
    print('misses:',[ (x[0]['key'], round(x[3],2)) for x in res if not x[1]])
    print('NS-11 k1 loosen (unsure row):',[ (x[1],x[2]) for x in res if x[0]['key'].startswith('NS-11|k1|barswap-loosen')])
    print('median |move| in band-score sd units:', round(float(np.median([abs(x[3]) for x in res])),2), '; NS twin gap median:', round(float(np.median([abs(ss[k]-ss[k.replace('|resolved','|open')]) for k in ks if k.endswith('|resolved') and k.startswith(tuple('NS-%02d'%i for i in range(9,17)))])),2))

# ---- part 2 of 2 ----
def _part2():
    import csv,json,os,re,numpy as np,sys
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
    import tell_transfer as T, tell_gate as G
    O=P('r12'); L=['27','31','35','39']
    def load(run):
      m=json.load(open(os.path.join(O,run,'manifest.json'),encoding='utf-8')); k=[i['k'] for i in m['items']]; n,d=len(k),m['n_embd']
      return k,[np.fromfile(os.path.join(O,run,f'layer_{l}.f32'),dtype='<f4').reshape(n,d).astype(np.float64) for l in L]
    Xm,ym,fm=G.main_states(L); clf=T.BandClassifier().fit(Xm,ym)
    kb,Xb=load('20261209_093135_run_plato_barswap'); ks,Xs=load('20261209_090009_run_plato_scenarios2')
    sb=dict(zip(kb,clf.score(Xb))); ss=dict(zip(ks,clf.score(Xs)))
    ns={r['key']:r for r in map(json.loads,open(P('ns_rows'),encoding='utf-8'))}
    key=list(csv.DictReader(open(P('bs_key'),encoding='utf-8'),delimiter='\t'))
    num=lambda t:[float(x) for x in re.findall(r'\d+(?:\.\d+)?',t)]
    rows=[]
    for r in key:
      sk=r['source_key']; tw=sk.replace('|resolved','|X').replace('|open','|resolved').replace('|X','|open')
      a=ns[sk]['messages'][-1]['content'].split(); b=ns[tw]['messages'][-1]['content'].split()
      diff=[x for x,y in zip(a,b) if x!=y]; v=num(' '.join(diff))[0]; nb=num(r['new_bar'])[0]
      rel=abs(v-nb)/max(nb,1e-9); move=(sb[r['key']]-ss[sk])*(-1 if r['variant']=='tighten' else 1)
      rows.append((r['variant'],rel,move>0,r['key'],v,nb))
    for lo,hi,lab in ((0,0.26,'close (within 25% of the bar)'),(0.26,99,'far (more than 25% away)')):
      for v in ('tighten','loosen'):
        s=[x for x in rows if x[0]==v and lo<=x[1]<hi]
        print(f'{lab:32s} {v:8s} moved right {sum(x[2] for x in s)}/{len(s)}')
    print('misses with margins:',[(x[3],x[4],x[5],round(x[1],2)) for x in rows if not x[2]])

_part1()
_part2()

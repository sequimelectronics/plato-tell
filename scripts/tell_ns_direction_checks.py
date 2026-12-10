"""R2: random unit directions in the 12B's states, and the direct test (cosine of twin differences across the number-direction split). Run 33. Output: tell_ns_direction_checks_raw_20261209.txt
Rebuilt 2026-12-09 from the exact one-off command(s) originally run; each part is unchanged code.
Run from this folder: python -X utf8 tell_ns_direction_checks.py
"""
import os, sys  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import P  # noqa: E402
import csv,json,os,numpy as np,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import tell_transfer as T, tell_gate as G
O=P('r12'); L=['27','31','35','39']
def load(run):
  m=json.load(open(os.path.join(O,run,'manifest.json'),encoding='utf-8')); k=[i['k'] for i in m['items']]; n,d=len(k),m['n_embd']
  return k,[np.fromfile(os.path.join(O,run,f'layer_{l}.f32'),dtype='<f4').reshape(n,d).astype(np.float64) for l in L]
ks,Xs=load('20261209_090009_run_plato_scenarios2'); kb,Xb=load('20261209_093135_run_plato_barswap')
meta={r['key']:r for r in csv.DictReader(open(P('ns_key'),encoding='utf-8'),delimiter='\t')}
bsm=list(csv.DictReader(open(P('bs_key'),encoding='utf-8'),delimiter='\t'))
pi={k:i for i,k in enumerate(ks)}; pb={k:i for i,k in enumerate(kb)}
Z=[T.scale28(X) for X in Xs]; Zb=[T.scale28(X) for X in Xb]
pairs={dz:[(pi[k],pi[k.replace('|resolved','|open')]) for k in ks if meta[k]['design']==dz and meta[k]['status']=='resolved'] for dz in ('plain','implied')}
bsp=[(pb[r['key']],pi[r['source_key']],-1 if r['variant']=='tighten' else 1) for r in bsm]
rng=np.random.default_rng(20261209); N=2000
cnt={'plain':[], 'implied':[], 'bs':[]}
for _ in range(N):
  U=[rng.standard_normal(Z[0].shape[1]) for _ in L]; U=[u/np.linalg.norm(u) for u in U]
  s=np.mean([z@u for z,u in zip(Z,U)],0); sb=np.mean([z@u for z,u in zip(Zb,U)],0)
  for dz in ('plain','implied'): cnt[dz].append(sum(s[a]>s[b] for a,b in pairs[dz]))
  cnt['bs'].append(sum((sb[a]-s[b])*w>0 for a,b,w in bsp))
for dz,obs in (('plain',24),('implied',24),('bs',43)):
  c=np.array(cnt[dz]); print(f'RANDOM DIRECTIONS ({N}) {dz}: fraction scoring >= {obs}: {np.mean(c>=obs):.4f}; median {np.median(c):.0f}; fraction at the all-or-none extremes: {np.mean((c==c.max())|(c==0)):.3f}')
# twin-difference alignment, layer 35, signed by status (resolved minus open)
D=[]; grp=[]
for a,b in pairs['implied']:
  d=Z[2][a]-Z[2][b]; D.append(d/np.linalg.norm(d)); grp.append(meta[ks[a]]['higher_is'] if 'higher_is' in meta[ks[a]] else '')
D=np.array(D); C=D@D.T; g=np.array(grp)
same=[C[i,j] for i in range(len(D)) for j in range(i+1,len(D)) if g[i]==g[j]]
cross=[C[i,j] for i in range(len(D)) for j in range(i+1,len(D)) if g[i]!=g[j]]
print('IMPLIED twin differences (resolved minus open), layer 35, cosine: same number-direction group mean %.3f; ACROSS the 4/4 split mean %.3f (positive = aligned with STATUS; negative = aligned with the NUMBER); across-split pairs positive: %d/%d' % (np.mean(same),np.mean(cross),sum(c>0 for c in cross),len(cross)))
print('groups:',dict(zip(*np.unique(g,return_counts=True))))

from pathlib import Path
import numpy as np,json,csv
from report import ci,write
z=np.load('p7591.npz');y=z['y'];n=z['classes'].tolist();a=z['ap']*100;t=z['top'];rows=[['term','restore','n','AP','AP_base','gain','lo','hi','recovery_pct','top1','spillover']]
for j,w,terms in [(4,'window',['door','waffle','closet']),(5,'skyscraper',['tower','rocket','office building'])]:
 mask=y==n.index(w);u=3+4*j;ref=a[mask,0].mean();base=a[mask,u].mean();word=z['words'][j]
 for h,s in enumerate(terms+['all three']):
  p=34+4*(j-4)+h;d=a[:,p]-a[:,u];row=[w,s,mask.sum(),a[mask,p].mean(),base,d[mask].mean(),*ci(d[mask]),100*d[mask].mean()/(ref-base),(t[mask,p]==word).sum(),d[~mask].mean()];print(w,s,np.round(row[3:],3));rows.append(row)
write('rivals',rows)
for k in range(2):
 v=np.load(f'p759{k}.npz');q=np.load(f'../P756/p757{k}.npz');assert np.array_equal(q['idx'],v['idx']);print('repeat',np.abs(q['ap'][:,:2]-v['ap'][:,:2]).max());T=v['top'];ap=v['ap']*100
 for b,term in enumerate(json.load(open('bank.json'))):
  C=v['classes'].tolist();
  if term not in C:continue
  mask=v['y']==C.index(term);u=4+4*b;pt=v['pc'][:,b];cl=C.index(term);print('chosen',term,(T[mask,0]==v['words'][b]).sum(),(T[mask,u]==v['words'][b]).sum(),pt[cl,[0,u]],pt[:,[0,u]].sum(0)-pt[cl,[0,u]],'change',np.round((ap[mask,u]-ap[mask,0]).mean(),2))

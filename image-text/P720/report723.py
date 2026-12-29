from audit import *
texts=json.loads(Path('controls.json').read_text()); rows=[['split','term','text','n','AP','delta','vs_selected','all_change','other_change','hits200','lo','hi']]
for k in range(2):
 z=np.load(f'p723{k}.npz');o=np.load(f'p721{k}.npz');f=np.load(f'fresh{k}.npz');C=f['classes'].tolist();a=z['ap'].astype('f8')*100;y=z['labels'];assert np.array_equal(z['idx'],o['idx']) and np.array_equal(y,o['y']) and str(z['freeze'])==sha(Path('freeze.json')) and z['checks'].max()<5e-5
 print('checks',k,z['checks']);n=o['names'].tolist();w=list(json.loads(Path('freeze.json').read_text())['prompts']);
 for h,l in enumerate(['harp','butterfly']):
  j=1+6*h;r=n.index('own'+str(w.index(l)));replay=abs(a[:,j]-o['ap'][:,r]*100);print('replay',replay.max(),replay.mean());assert replay.mean()<.01; m=y==C.index(l) if l in C else np.zeros(len(y),bool)
  for ix,t in enumerate(texts[h]):
   d=a[:,j+ix]-a[:,0];g=a[:,j+ix]-a[:,j];v=[k+1,l,t,int(m.sum())];lohi=np.percentile(np.random.default_rng(42).choice(g[m],size=(10000,m.sum())).mean(1),[2.5,97.5]) if m.any()else ['',''];v.extend([a[m,j+ix].mean(),d[m].mean(),g[m].mean()] if m.any()else ['','','']);v.extend([d.mean(),d[~m].mean(),z['hits'][m,j+ix].mean() if m.any()else '',*lohi]);rows.append(v)
   if m.any():print(t,np.round(v[4:],3))
table(A/'controls.csv',rows)

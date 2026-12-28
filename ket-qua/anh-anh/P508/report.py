from audit import *
rows=[['split','method','train','heldout','perfect_pct','singleton_perfect_pct','heldout_singleton','heldout_other','tie_first_pct','median_count','n','otherperfect_pct']]
for k in range(2):
 p=A/f'terms{k}.npz'
 if not p.exists():continue
 a=np.load(p);y=a['y'];b=np.load(A.parent/f'P302/{k}.npz');h=np.load(A.parent/f'P301/{k}.npz')['h'];assert np.array_equal(a['group'],b['group']) and np.array_equal(y,b['y']) and np.array_equal(h[:,0],a['top']);print('size',a['out'].shape)
 for m,name in enumerate(['common','any','no-name']):
  v=a['out'][:,:,m].astype('f8');w=v[:,:,0].astype(int);scores=b['ap'];S=np.stack([scores[t,w[t],y] for t in (0,1)]);T=np.stack([scores[1-t,w[t],y] for t in (0,1)]);e=abs(S-v[:,:,1]).max();r=abs(T-v[:,:,4]).max();print(k,name,'error',e,r);assert max(e,r)<1e-5
  I=(S==1);J=I&(v[:,:,2]==1);K=v[:,:,3]>0
  row=[k+1,name,100*S.mean(dtype='f8'),100*T.mean(dtype='f8'),100*I.mean(),100*J.mean(),100*T[J].mean(dtype='f8')if J.any()else None,100*T[~J].mean(dtype='f8'),100*K.mean(),np.median(v[:,:,2]),J.size,100*(I&~J).mean()];rows.append(row);print([round(float(q),4)if q is not None and type(q)!=str else q for q in row])
  if m==0:
   ref={r['metric']:float(r['mean']) for r in csv.DictReader((A.parent/'P507/group.csv').open()) if r['group']=='all' and int(r['split'])==k+1};print('vs 507',row[2]-ref['samehalf'],row[3]-ref['map'])
  if m==1:print('P302 diff',abs(T-b['x'][:,:,3]).max())
if len(rows)==7:table(A/'coverage.csv',rows)

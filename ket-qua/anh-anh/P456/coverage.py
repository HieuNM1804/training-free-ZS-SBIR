from audit import *
P=A.parent
rows=[['ext','group','rule','n','selected','delta','lo','hi','pilot','share']]
for k in [0,1]:
 d=P/f'P350/residual350a/{k}';m,y,X=read(d);s=np.array(m['indices']);n=len(y)
 T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);b,a,z=[np.load(P/f'P{i}/{k}.npz') for i in (376,445,448)]
 u=np.load(P/f'P289/{k}/rank289.npz')['q'];r=b['ranks'][:,0];assert all(np.array_equal(u>j,r>j) for j in (0,1,32,512));assert np.array_equal(y,b['y'][s]) and np.array_equal(a['sel'],z['sel']) and np.array_equal(z['w'],b['w'])
 x=b['scores'][:,k,0].astype(float)*100;w=b['w'][s];cnt=(T[:,1:]==w[:,None,None]).sum((1,2));I=z['sel'];g=(a['delta'][:,1,0]>1e-12)&(r[I]>32)&(b['w'][I]>=0);idx=I[g];G=np.zeros_like(x);G[idx]=z['scores'][g,32].astype(float)*100-x[idx]
 primary=np.isin(s,idx);deep=b['ranks'][s].min(1)>512
 assert np.array_equal((T[:,0]==w[:,None]).any(1),(r[s]>0)&(r[s]<=32))
 for group,H in [('outside',primary),('deep',primary&deep),('near',primary&~deep)]:
  for role,v in [('all',H),('any',H&(cnt>0)),('repeat',H&(cnt>=2)),('orthogonal',H&(cnt==0))]:
   gain=G[s].clip(0);t=gain*v;row=[k+1,group,role,H.sum(),v.sum(),*ci(t,y)[:3],x[s].mean()+t.mean(),t.sum()/gain[H].sum()];rows.append(row);print(*row[:5],np.round(row[5:],3))
table(A/'coverage.csv',rows)

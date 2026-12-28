from audit import *
rows=[['ext','term','effect','lo','hi']];brows=[['ext','option','count','contribution','global_expected','cka_rank','ap_rank']]
for k in (0,1):
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);d=x[:,1:,0]-x[:,1:2,0];a=np.load(A.parent/f'P371/{k}.npz')['selector'][:,0].argmax(1)
 c=np.unique(y);C=len(c);n=len(y);i=np.arange(n);sel=np.eye(23)[a];assert len(a)==n==40*C
 gram=np.concatenate([np.load(p/f)['geometry'] for f,h in json.loads((p/'checksums.json').read_text())])[:,:,0]
 gram=np.column_stack([np.zeros(n),gram]);assert np.all(gram>=-1e-5)
 def grouped(z):return np.array([z[y==cl].mean(0) for cl in c])
 pc=grouped(sel);dc=grouped(d);sc=grouped(d[i,a]);bc=(pc*dc).sum(1)
 r=np.random.default_rng(42).integers(C,size=(10000,C));wt=np.vstack([np.ones(C),np.eye(C)[r].sum(1)])/C
 U=(wt@dc).mean(1);G=((wt@dc)*(wt@pc)).sum(1);B=wt@bc;S=wt@sc
 assert abs(S[0]-d[i,a].mean())<1e-8
 def rank(z):return ((z<z[i,a,None]).sum(1)+.5*(z==z[i,a,None]).sum(1))/23
 gr,ar=rank(gram),rank(d)
 for nm,arr in [('U',U),('A',G),('B',B),('S',S),('global',G-U),('class',B-G),('sketch',S-B),('gram',wt@grouped(gr)),('ap_rank',wt@grouped(ar))]:
  val=[arr[0],*np.quantile(arr[1:],[.025,.975])];rows.append([k+1,nm,*val]);print(k+1,nm,np.round(val,4))
 for j in range(23):
  ix=a==j;brows.append([k+1,j,int(ix.sum()),d[ix,j].sum()/n,d[:,j].mean()*ix.mean(),gr[ix].mean() if ix.any() else 0,ar[ix].mean() if ix.any() else 0])
 print('largest loss',sorted(brows[-23:],key=lambda r:r[3])[:3])
table(A/'terms.csv',rows);table(A/'blocks.csv',brows)

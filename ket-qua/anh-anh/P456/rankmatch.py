from audit import *
P=A.parent
rows=[['ext','cut','test','pairs','anchors','controls','classes','true','other','diff','lo','hi','anchor_diff','anchorlo','anchorhi']]
for k in (0,1):
 d=P/f'P350/residual350a/{k}';m,y,X=read(d);z=np.load(P/f'P351/{k}.npz');w=z['w'];rank=z['r'].astype(int);C=len(w)
 T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);N=np.stack([(T[:,1:]==a).sum((1,2)) for a in w],1)
 assert np.array_equal(y,z['y']) and np.array_equal(N[:,w>=0]>0,z['h'][:,w>=0])
 rng=np.random.default_rng(42);W=rng.multinomial(C,np.full(C,1/C),size=10000).astype(float)
 for cut in (32,512):
  for test in ('any','repeat','given_hit'):
   pairs=[]
   for i,c in enumerate(y):
    r=rank[i,c]
    if w[c]<0 or r<=cut:continue
    J=np.where((y!=c)&(rank[:,c]>cut)&(np.maximum(rank[:,c],r)*20<=21*np.minimum(rank[:,c],r)))[0]
    pairs.extend((i,j) for j in J if test!='given_hit' or min(N[i,c],N[j,c])>0)
   I,J=np.array(pairs).T;g=y[I];t=1 if test=='any' else 2
   a=(N[I,g]>=t)*100.;b=(N[J,g]>=t)*100.;u=np.bincount(I)[I]
   def avg(x):return np.bincount(g*C+y[J],weights=x,minlength=C*C).reshape(C,C)
   def ci2(x):
    v=((W@avg((a-b)*x))*W).sum(1);l=((W@avg(x))*W).sum(1);return [np.average(a-b,weights=x),*np.percentile(v[l>0]/l[l>0],[2.5,97.5])]
   row=[k+1,cut,test,len(I),len(set(I)),len(set(J)),len(set(g)),a.mean(),b.mean(),*ci2(np.ones(len(I))),*ci2(1/u)];print(*row[:7],np.round(row[7:],3));rows.append(row)
table(A/'rankmatch.csv',rows)

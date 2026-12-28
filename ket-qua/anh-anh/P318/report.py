from audit import *
rows=[['split','part','low','high','n','gain','lo','hi','optimistic','entered','entered_gain']]
for k in [0,1]:
 a=np.load(A.parent/f'P294/{k}.npz');b=np.load(A.parent/f'P316/{k}mass316.npz');r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'];y=a['y'];assert np.array_equal(y,b['y']);base=b['x'][0,:,5].astype(float)*100;diff=a['x'][:,list(a['r']).index(32)].astype(float)*100-base
 d=A.parent/f'P310/null310a/{k}';m,l,x=read(d);j=np.array(m['indices']);ok=np.zeros(len(y),bool);ok[j]=True;h=np.vstack([np.load(f)['tokens'] for f in sorted(d.glob('part*.npz'))]).reshape(len(l),6,32);w=np.load(A.parent/f'P301/{k}.npz')['w'][y];added=np.zeros(len(y),bool);added[j]=(h[:,1]==w[j,None]).any(1)&(r[j]>32);assert np.array_equal(y[j],l)
 for name,g in [('all',np.ones(len(y),bool)),('pilot',ok)]:
  for low,high in [(32,128),(128,512),(512,2048),(2048,8192),(8192,32875)]:
   band=(r>low)&(r<=high);z=diff*band;oracle=base+np.maximum(diff,0)*((r>32)&(r<=high));row=[k+1,name,low,high,(band&g).sum(),*ci(z[g],y[g])[:3],oracle[g].mean(),(added&band&g).sum() if name=='pilot' else '',(z*added)[g].mean() if name=='pilot' else ''];rows.append(row);print(*[round(q,3) if isinstance(q,float) else q for q in row])
table(A/'budget.csv',rows)

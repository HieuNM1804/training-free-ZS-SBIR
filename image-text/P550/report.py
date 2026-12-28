from audit import *
rows=[['ext','n','word','contrast','effect','lo','hi','wins','classes','gain','loss']]
for k in range(2):
 a=np.load(A.parent/f'P549/terms{k}.npz');b=np.load(A.parent/f'P540/terms{k}.npz');j=a['I'];y=a['y'][j];assert np.array_equal(a['v'][:,:,:,:33],b['v'][j]) and np.array_equal(a['proposals'],b['proposals'][j])
 U,X,N=[q[:,:,1:] for q in np.split(100*a['v'][:,:2,0].astype(float),3,axis=2)];assert not (a['proposals']==a['w'][j,None]).any()
 def V(s,t):
  w=s==s.max(2,keepdims=True);return ((w*t[:,::-1]).sum(2)/w.sum(2)).mean(1)
 def test(x):
  aa,ab,ba,bb=V(U,U),V(U,x),V(x,U),V(x,x);p=.5*(aa-ba+ab-bb);q=.5*(aa-ab+ba-bb);assert np.allclose(p+q,aa-bb)
  return np.stack([aa,ab,ba,bb,aa-ba,aa-ab,p,q,aa-ba-ab+bb])
 x,n=test(X),test(N)
 for tag,z in [('name',x),('neighbor',n),('difference',x-n)]:
  for key,col in zip(['full','score-hidden','select-hidden','both-hidden','select-loss','score-loss','select-phi','score-phi','interaction'],z):
   r=[k+1,len(j),tag,key,*ci(col,y)];rows.append(r)
   if tag=='name' or tag=='difference' and key.endswith(('loss','phi')):print(*r[:4],np.round(r[4:7],4))
table(A/'factorial.csv',rows)

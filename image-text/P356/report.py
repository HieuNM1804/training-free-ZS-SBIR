from audit import A,read,ci,table,np
from itertools import permutations

def shap(v):
 n=round(np.log2(len(v)));out=np.zeros((n,v.shape[1]))
 for perm in permutations(range(n)):
  src=0
  for j in perm:
   dest=src|(1<<j);out[j]+=v[dest]-v[src];src=dest
 out/=6 if n==3 else 120
 assert np.allclose(out.sum(0),v[-1]-v[0]);return out

rows=[['split','readout','metric','group','n','term','delta','lo','hi','positive','C','gain','loss']];shares=[]
for k in range(2):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P354/{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}')
 assert not z['gap'].any() and np.array_equal(z['side'],old['side']) and np.array_equal(y,z['y'])
 vals=z['values'];assert np.array_equal(vals[:,:,0,:,:][:,:,:,[0,31]],old['values'][:,:,:,:2])
 r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 for jj,mode in enumerate(['KD','dot']):
  for col,metric in enumerate(['AP','P100']):
   v=vals[:,:,jj,col,:].astype(float).mean(1).T*100
   a,b,c=shap(v[[0,1,6,7,24,25,30,31]])
   h,bu,bd,cu,cd=shap(v)
   for grp,mask in [('all',r==r),('covered',r>0),('hit',(r>0)&(r<=32)),('miss',r>32),('deep',r>512),('missing',r<=0)]:
    if jj==0 and col==0:shares.append([k+1,grp,*z['shares'].reshape(len(y),2,2,5)[mask].mean((0,1)).flatten()])
    rec=[]
    for term,eff in zip(['total','A','B','C','B-C','sketch','Bup','Bdown','Cup','Cdown','Bup-Bdown','Cup-Cdown','Bfirst','Bfinal'],[a+b+c,a,b,c,b-c,h,bu,bd,cu,cd,bu-bd,cu-cd,v[6]-v[0],v[-1]-v[25]]):
     res=ci(eff[mask],y[mask]);rows.append([k+1,mode,metric,grp,mask.sum(),term,*res]);rec.append(res[0])
    if grp=='covered' or (grp=='deep' and mode=='KD'):print(k+1,mode,metric,grp,np.round(rec,3),'B-C',np.round(ci((b-c)[mask],y[mask])[:3],3))
table(A/'contrast.csv',rows);table(A/'shares.csv',[['split','group']+[s+v for s in ['pos','neg'] for v in ['A','Bup','Bdown','Cup','Cdown']]]+shares)

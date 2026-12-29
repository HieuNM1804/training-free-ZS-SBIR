from audit import *
w=json.loads((A.parent/'P717/names.json').read_text());r=[['split','pair','metric','from','to','delta','lo','hi','wins','nc']];s=[['split','term','readout','auc','tail','fixed_raw','fixed_post','AP','hits']]
for k in (0,1):
 p=np.load(f'p727{k}.npz');z=np.load(f'p728{k}.npz');C=[x.replace('_',' ')for x in z['classes']];i=np.array([j for j,x in enumerate(C)if x in w]);u=np.array([w.index(C[j])for j in i]);n=len(i);assert n==[18,14][k] and z['N']==[17100,12552][k] and all(np.array_equal(p[x],z[x])for x in ['bank','model','classes'])
 v=z['v'].astype('f8')[i,:,u,:];print(k,n,v.shape,z['fields']);assert np.isfinite(v).all() and (v[:,:,:5]<=1).all() and (v>=0).all()
 err=abs(v[:,:2,0]-p['photo'][i,u,:2,0]).max();print('max AUROC diff',err);assert err<.0001
 assert np.allclose(v[:,0,1],v[:,0,2]) and np.allclose(v[:,2,1],v[:,2,3]);assert (v[:,:,1]<=v[:,:,0]+1e-6).all()
 v[:,:,:5]*=100
 for l,h in enumerate(i):
  for j,name in enumerate(z['names']):s.append([k+1,C[h],name,*v[l,j]])
 for a,b in [(0,1),(2,3),(3,4),(0,2),(1,3)]:
  for j,me in enumerate(z['fields']):
   x=v[:,a,j];y=v[:,b,j];row=[k+1,z['names'][a]+' to '+z['names'][b],me,x.mean(),y.mean(),*ci(y-x,i)[:5]];r.append(row)
   if j in (0,1,4,5,2 if a==0 else 3):print(k+1,row[1],me,np.round(row[3:8],3))
table(A/'tails728.csv',r);table(A/'classes728.csv',s)

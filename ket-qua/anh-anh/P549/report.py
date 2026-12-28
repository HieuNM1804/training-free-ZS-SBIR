from audit import *
rows=[['ext','n','measure','mean','lo','hi','wins','classes','gain','loss']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P540/terms{k}.npz');q=np.load(A.parent/f'P302/{k}.npz');j=a['I'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][a['idx']];y=a['y'][j];v=a['v'][:,:2,0].astype(float)*100;T=q['ap'][:,a['proposals'],y[:,None]].transpose(1,0,2).astype(float)*100
 assert np.array_equal(j,np.where((r>32)&(r<=512))[0]) and np.array_equal(a['v'][:,:,:,:33],b['v'][j]) and np.array_equal(a['proposals'],b['proposals'][j]) and np.array_equal(q['group'],a['side'])
 assert all(np.array_equal(a[f],b[f]) for f in ['idx','psha','qsha','y','w']);assert not (a['proposals']==a['w'][j,None]).any()
 def val(S,Q):
  m=S==S.max(-1,keepdims=True);return ((m*Q[:,::-1]).sum(-1)/m.sum(-1)).mean(1)
 U,X,B=np.split(v,3,axis=2);u,x,b=[p[:,:,1:]for p in [U,X,B]];w=val(T,T)
 for name,score in [('word',w),('full',val(u,u)-w),('drop',val(u,x)-w),('adj',val(u,b)-w),('reselect',val(x,x)-w),('sensitivity',val(u,b)-val(u,x)),('DD loss',(U[:,:,0]-X[:,:,0]).mean(1)),('DD control',(B[:,:,0]-X[:,:,0]).mean(1)),('diff-in-diff',val(u,b)-val(u,x)-(B[:,:,0]-X[:,:,0]).mean(1))]:
  row=[k+1,len(j),name,*ci(score,y)];rows.append(row);print(k,name,np.round(row[3:6],4))
table(A/'sensitivity.csv',rows)

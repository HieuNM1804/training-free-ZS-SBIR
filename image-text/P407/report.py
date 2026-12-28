from audit import *
rows=[['split','term','n','mean','lo','hi','up','classes','gain','loss']];blocks=[['split','block','normal','frozen','matched','R_all','R_cls','R_patch','pct_R_pos']]
for k in (0,1):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');s=z['scores'][:,k].astype(float)*100;g=z['gain'].astype(float)
 assert np.array_equal(y,z['y']) and g.shape==(len(y),11,3) and s.shape==(len(y),23) and np.isfinite(g).all() and np.isfinite(s).all()
 dd=x[:,1,0];err=abs(dd-s[:,0]);print('DD drift',k+1,err.mean(),err.max());assert err.mean()<.002
 normal=x[:,2::2,0];frozen=s[:,1::2];match=s[:,2::2];R=g[:,:,0];assert normal.shape==R.shape
 for j in range(11):
  blocks.append([k+1,j+1,normal[:,j].mean(),frozen[:,j].mean(),match[:,j].mean(),*g[:,j].mean(0),100*np.mean(R[:,j]>0)])
 print('DD',dd.mean(),'median R',np.median(g,axis=(0,1)))
 for tag,t in [('normal-DD',normal-dd[:,None]),('normal-frozen',normal-frozen),('normal-matched',normal-match),('R_positive_pct',100*(R>0)),('R_cls_positive_pct',100*(g[:,:,1]>0)),('R_patch_positive_pct',100*(g[:,:,2]>0))]:
  v=ci(t.mean(1),y);rows.append([k+1,tag,len(y),*v]);print(tag,np.round(v[:3],5))
 for name,mask in [('pos',R>0),('nonpos',R<=0)]:
  u=mask.any(1)
  if not u.any():continue
  t=((normal-match)*mask).sum(1)[u]/mask.sum(1)[u];v=ci(t,y[u]);rows.append([k+1,'normal-matched_'+name,len(t),*v]);print(name,len(t),np.round(v[:3],5))
table(A/'effects.csv',rows);table(A/'blocks.csv',blocks)

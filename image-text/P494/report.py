from audit import *
rows=[['ext','group','n','classes','post_share','pre_share','delta','lo','hi','post_undo_add','post_undo_loss','post_median_words','loo_min','loo_max']]
for k in range(2):
 a=np.load(A.parent/f'P493/terms{k}.npz');b=np.load(A/f'terms{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}')
 assert all(np.array_equal(a[z],b[z])for z in ['idx','qsha','psha','scores','hit','y','dist']);assert np.array_equal(y,b['y'])and np.array_equal(x[:,1,0],b['scores'][:,k,0].astype(float)*100)
 def measure(z):
  g=z['gap'];d=z['parts'];assert abs(g[:,1]-g[:,0]-d[:,6]).max()<2e-6;return (g[:,0]>0)&(g[:,1]<0),100*d[:,0]/d[:,:2].sum(1)
 f,u=measure(a);h,v=measure(b);song=np.array(m['names'])[y]=='songbird';assert not np.any(h&~f)
 for tag,t in [('post',f),('fixed',h),('DD_won',b['gap'][:,0]>0),('post_without_song',f&~song),('song',f&song)]:
  if not t.any():continue
  p=a['parts'][t];lab=y[t];g=(u-v)[t];c=np.unique(lab);stat=ci(g,lab)[:3] if len(c)>1 else [g.mean(),None,None];loo=[g[lab!=j].mean()for j in c]if len(c)>1 else [None];row=[k+1,tag,t.sum(),len(c),u[t].mean(),v[t].mean(),*stat,*(p[:,2:4]>0).sum(0),np.median(p[:,4]),min(loo),max(loo)];print(*row);rows.append(row)
table(A/'comparison.csv',rows)

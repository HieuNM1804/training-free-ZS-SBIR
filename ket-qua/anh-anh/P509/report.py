from audit import *
rows=[['ext','tie_pct','changed_pct','score_before','score_after','score_count','delta','lo','hi','singleton_pct','remaining_pct','median_ties','share_drop_pct']]
for k in (0,1):
 a=np.load(A/f'terms{k}.npz');b=np.load(A.parent/f'P508/terms{k}.npz');assert all(np.array_equal(a[z],b[z]) for z in ('y','group','top'))
 v=a['out'].astype(float);x,u,r=v.transpose(1,0,2,3);y=a['y'];g=a['top'];assert np.array_equal(x[:,:,:5],b['out'][:,:,0][:,:,[0,1,2,4,5]])
 def ag(z):return z.mean(0)*100
 for side in [0,1]:
  for word in np.unique(g):
   j=g==word;assert abs((u[side,j,1]-x[side,j,1]).sum())<1e-6;assert (u[side,j,2]-x[side,j,2]).sum()>=0
 t=x[:,:,5]>1;change=x[:,:,0]!=u[:,:,0];assert not (change&~t).any();s1=(x[:,:,1]==1)&(x[:,:,2]==1);s2=(u[:,:,1]==1)&(u[:,:,2]==1);d=x[:,:,1]-x[:,:,3];drop=(d*s1).sum()/d.sum();row=[k+1,t.mean()*100,change.mean()*100,*[ag(z[:,:,3]).mean()for z in (x,u,r)],*ci(ag(u[:,:,3]-x[:,:,3]),y)[:3],s1.mean()*100,s2.mean()*100,np.median(x[:,:,5]),drop*100];rows.append(row);print('pilot',np.round(row,5))
table(A/'ties.csv',rows)

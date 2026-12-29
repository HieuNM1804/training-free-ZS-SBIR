from audit import *
rows=[['split','scope','contrast','mean_log','lo','hi','wins','classes','fold0','fold1']]
for k,h in enumerate(['0a96df8d6e7786bccb1d88891c9b91926c096f386c57154e87674ebdf38938b7','5c5d380bb2f220d1f30736494fb02f6aeefc727a0433e1eb1c11f05be96af1e1']):
 p=A/f'p667{k}.npz';assert sha(p)==h;z=np.load(p);o=np.load(A.parent/'P643'/f'd652{k}.npz');n=z['names'].tolist();assert all(np.array_equal(o[i],z[i]) for i in ['y','idx']);err=abs(o['v'][:,[0,5],0]-z['ap']).max();assert err<2e-5
 for mode in (['all','without_pair'] if k else ['all']):
  x=z['v'].copy();assert np.isfinite(x).all()
  if mode=='without_pair':x[:,n.index('tree'),n.index('saw')]=0
  u=x.sum(2);assert u[:,:,0].min()>0
  d=(u[:,:,2:5]-u[:,:,5:8])/u[:,:,0:1];c,b,r=d.transpose(2,0,1)
  for label,v in [('confused',c),('own',b),('rest',r),('confused_minus_rest',c-r),('own_minus_rest',b-r),('confused_minus_own',c-b)]:
   row=[k+1,mode,label,*ci(v.mean(0),np.arange(len(n)))[:5],*v.mean(1)];rows.append(row);print(*row[:3],np.round(row[3:],4))
table(A/'results667.csv',rows)

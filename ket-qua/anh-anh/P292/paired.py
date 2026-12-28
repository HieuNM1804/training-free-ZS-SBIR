"""Paired post-hoc accounting. No scoring, inference or configuration choice."""
from audit import *
rows=[['split','group','n','base_ap','oracle_ap','pre_ap','oracle_contribution','pre_contribution','share_of_oracle','above512','old_rank_median']]
for k in (0,1):
    d=A.parent/'P288/rank288a'/str(k);m,y,x=read(d);z=np.load(d/'single.npz');v=np.load(A/f'{k}.npz');assert np.array_equal(y,v['y'])
    o=np.column_stack([x[:,list(m['scores']).index('sketch')],z['x'][:,::2].astype('f8')*100]).mean(1)
    ranks=np.load(A.parent/'P290'/str(k)/'depth.npz')['r'];a=ranks[:,0];b=ranks[:,2];u=v['x'].astype('f8')*100
    r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];print('rank drift',sum(a!=r),'5',sum((a<=5)!=(r<=5)),'512',sum((a<=512)!=(r<=512)))
    added=(a>5)&(b<=5);lost=(a>0)&(a<=5)&(b>5);tail=a>512
    assert not (tail&added).any();g=o-x[:,0];change=u[:,2]-u[:,0]
    for name,take in [('all',a==a),('enter',added),('exit',lost),('stays_out',(a>5)&(b>5)),('stays_in',(a>0)&(a<=5)&(b<=5)),('unavailable',a<0),('other',~added&~lost),('tail',tail),('enter_from_6_32',added&(a<=32)),('not_enter',~added)]:
        row=[k+1,name,int(take.sum()),x[take,0].mean(),o[take].mean(),u[take,2].mean(),g[take].sum()/len(y),change[take].sum()/len(y),100*g[take].sum()/g.sum(),sum(take&tail),np.median(a[take])];rows.append(row);print(name,*np.round(row[2:],4))
    assert abs(sum(row[7] for row in rows[1:] if row[0]==k+1 and row[1] in ['enter','exit','other'])-change.mean())<1e-6
table(A/'paired.csv',rows)

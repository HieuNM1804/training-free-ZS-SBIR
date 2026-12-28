"""Offline paired attribution of P288 intervention at equal numbers of affected queries."""
from audit import *
rows=[['split','eligible','new_top5','from_6_32','gain_those','gain_uniform','gain_same_class_counts','diff','lo','hi','ambiguous']]
for k in [0,1]:
    d=A.parent/'P288/rank288a'/str(k);m,y,x=read(d);v=np.load(d/'single.npz');o=np.column_stack([x[:,list(m['scores']).index('sketch')],v['x'][:,::2].astype('f8')*100]).mean(1)
    r=np.load(A.parent/'P290'/str(k)/'depth.npz')['r'];q=r[:,0];eligible=q>5;new=eligible&(r[:,2]<=5);g=o-x[:,0]
    pr=np.bincount(y,weights=new)/np.maximum(1,np.bincount(y,weights=eligible));w=pr[y]*eligible
    assert np.allclose(np.bincount(y,weights=new),np.bincount(y,weights=w))
    actual=np.mean(g*new);uniform=np.mean(g*eligible)*sum(new)/sum(eligible);matched=np.mean(g*w)
    row=[k+1,int(sum(eligible)),int(sum(new)),int(sum(new&(q<=32))),actual,uniform,matched,*ci(g*(new-w),y)[:3],int(sum((pr==1)|(pr==0)))];print(row);rows.append(row)
table(A/'matched.csv',rows)

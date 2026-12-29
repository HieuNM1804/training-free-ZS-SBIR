from audit import *
splits=[np.load(A/f'd584{k}.npz')for k in range(2)]
y=np.concatenate([z['ids']for z in splits]);assert np.array_equal(np.sort(y),np.arange(83))
s=np.concatenate([z['S']for z in splits]);assert s.shape==(83,7,16,16) and np.isfinite(s).all()
pos=s.diagonal(axis1=2,axis2=3)[...,None];wins=((pos>s)+.5*(pos==s)).sum(3)-.5
z=wins.mean(2)*100/15
arms=['FP','mean','B','A','A_shuffle','centered','centered_shuffle']
rows=[['arm','reference','Pwin','delta','lo','hi','classes_better','classes','gross_up','gross_down']]
for j,name in enumerate(arms):
 for b in [-1,0]+({2:[1],3:[4],5:[6]}.get(j,[])):
  if j==b:continue
  v=z[:,j];row=[name,arms[b]if b>=0 else 'chance',v.mean(),*ci(v-(z[:,b] if b>=0 else 50.),y)];rows.append(row);print(*row[:2],np.round(row[2:6],3))
table(A/'d584.csv',rows);table(A/'d584-classes.csv',[['ref_class',*arms],*[[i,*r]for i,r in sorted(zip(y,z))]])
a=np.load(A/'d5770.npz')['out'];assert np.allclose(a.sum(-1),1) and np.array_equal(a,np.load(A/'d5771.npz')['out'])
table(A/'d577.csv',[['axes','signal','Q1','Q2','Q3','Q4'],*[[name,typ,*(row*100)] for name,g in zip(['paired','shuffled','random'],a.reshape(2,3,4,4).mean(0)) for typ,row in zip(['between_classes','sources','sketch_variation','text'],g)]])

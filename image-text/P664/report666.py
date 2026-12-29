from audit import *
z=np.load(A/'p6661.npz');assert sha(A/'p6661.npz')=='cd76211ef2ffee6fea966420221c6ee19aee0824cf85121107a56d067a9de506'
x=z['study'];sub=z['sub'];old=np.load(A/'p6641.npz');assert len(np.unique(z['ids']))==len(x)==700 and len(set(old['keys'][sub]))==78
assert np.all(old['names'][old['cls'][sub]]=='tree') and np.array_equal(old['spl'][sub,0],np.repeat([0,1],[40,38]))
ref=np.empty(320)
for k in (0,1):
 a=np.load(A/f'p665sum{k}.npz');ref[a['ix']]=a['v'][:,1,list(a['names']).index('saw')]
e=abs(ref[sub]-z['effect']);print('error',e.max(),e.mean());assert e.max()<0.002
rows=[['weight','n','d_tree_first','d_tree_other','d_saw','d_rest','d_logZ','tree_minus_rest','tree_minus_saw']]
for tag,v in [('all',np.ones(len(x))),('harm_first',np.maximum(-x[:,0],0)),('same_support',(x[:,0]<0).astype(float))]:
 w=v/v.sum();d=w@x[:,2:];row=[tag,int((w>0).sum()),*d,d[1]-d[3],d[1]-d[2]];rows.append(row);print(tag,np.round(row[1:],5))
table(A/'results666.csv',rows)

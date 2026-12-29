from audit import *
u=[np.load(A/f'd599{i}.npz') for i in [0,1]]
ids=np.concatenate([p['ids']for p in u]);assert np.array_equal(np.sort(ids),np.arange(83))
x=np.concatenate([p['ap']for p in u])[np.argsort(ids)].astype(float)*100
assert x.shape==(83,16,2,2) and np.isfinite(x).all() and x.max()<=100.00001
Y=np.broadcast_to(np.arange(83)[:,None,None],x.shape[:3]);rows=[['method','n','stat','partner','different_source','delta','lo','hi','wins','classes','up','down']];cl=[['method','class','low','partner80','different80','partnerAP','differentAP']]
for j,name in enumerate(['FP','DD']):
 a=x[:,:,:,j];mask=a<20;b=a[:,:,::-1];print(name,'reference AP',a.mean(),'low',int(mask.sum()))
 vals=[]
 for stat,v in [('rescue',100.*(b>=80)),('meanAP',b)]:
  other=(v.sum(1,keepdims=True)-v)/15;d=(v-other)[mask];r=[name,len(d),stat,v[mask].mean(),other[mask].mean(),*ci(d,Y[mask])];rows.append(r);print(r);vals.extend([v,other])
 for i in range(83):cl.append([name,i,int(mask[i].sum()),*[z[i][mask[i]].mean() if mask[i].any() else '' for z in vals]])
table(A/'d599.csv',rows);table(A/'d599-classes.csv',cl)

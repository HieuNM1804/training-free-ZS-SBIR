from path_pairs import *
import accounting as m
rng=np.random.default_rng(42);samples=[];counts=[];aps=[]
for j in range(25):
    x=rng.normal(size=(16,31)).round(1);a=np.argsort(-x,axis=1,kind='stable');rel=np.arange(31)<7;samples.append(account(x,rel,a))
    ranks=np.argsort(a,axis=1);wrong=ranks[:,:7,None]>ranks[:,None,7:]
    aps.append((np.arange(1,8)/(np.sort(ranks[:,:7],axis=1)+1)).mean(1))
    counts.append(np.stack([(wrong[1]&~wrong).sum((1,2)),(~wrong[1]&wrong).sum((1,2))],axis=1))
z={'ap_all':np.stack(aps),'path_data':np.stack(samples),'pair_changes':np.stack(counts)}
assert z['pair_changes'].shape==(25,16,2)
out={};m.write=lambda k,v:out.update({k:v});m.analyze({'classes':[str(i) for i in range(25)],'pairs':[[i,1] for i in range(16)]},z,m.Bootstrap(np.arange(25)))
print('compared to independent brute force on 25 synthetic classes',list(out))

"""Outcome audit only. No class information is used by the retrieval code."""
from ce_eval import *
from common import C
init()
for j in '12':
    b=np.load(f'ce_apbase{j}.npz');a=np.load(f'ce_apagreement{j}.npz');y=b['y']
    assert np.array_equal(y,a['y'])
    baseline=a['power'][:,0]
    gains=b['old'][:,0]-baseline
    stats=[]
    for i in np.unique(y):
        h=y==i
        stats.append([int(i),int(h.sum()),*np.round([x[h].mean() for x in [baseline,b['p376'][:,0],b['old'][:,0],a['mean'][:,0]]],4).tolist(),round(float(np.maximum(0,gains[h]).sum()/len(y)),5),round(float(np.maximum(0,-gains[h]).sum()/len(y)),5)])
    stats.sort(key=lambda r:-r[-2]);save('ce_classes',j,{'columns':['id','n','power','P376','old','plain','opportunity','risk'],'rows':stats})
print('DONE')

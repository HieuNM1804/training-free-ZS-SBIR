"""AP ceilings for switching an existing QG ranking. Diagnostics use labels."""
from selcore import *

def run(j):
    z=np.load('ce_apminimal'+j+'.npz')
    x=np.load('ce_constrained_local'+j+'.npz')
    y=z['y']; assert np.array_equal(x['y'],y)
    q=z['qg'][:,0]; p=z['qg'][:,2]
    real=x['data'][:,0]; neg=x['data'][:,1:]
    masks={'all':q>=0, 'miss':p<10, 'mixed':(p>=10)&(p<90), 'hit':p>=90}
    base=np.load('ce_apbase'+j+'.npz'); assert np.array_equal(y,base['y'])
    assert np.allclose(real[:,3],base['old'][:,0],atol=.01)
    def proxy(v):return np.maximum(q,v)
    null=np.maximum(q[:,None],neg[:,:,1]).mean(1)
    mat=np.stack([q,proxy(real[:,0]),proxy(real[:,3]),proxy(real[:,1]),null,
                  proxy(real[:,1])-null,real[:,1],real[:,3]],1)
    groups={k:[int(h.sum()),*mat[h].mean(0).tolist()] for k,h in masks.items()}
    assert sum(groups[k][0] for k in ('miss','mixed','hit'))==len(y)
    out={'columns':['n','qg','switch_fp','switch_selected','switch_best_of_50','switch_mixed50','difference','best_of_50','selected'],
         'groups':groups,'delta':ci(mat[:,5],y),'delta_miss_contribution':ci(mat[:,5]*masks['miss'],y),
         'opportunity':ci(mat[:,3]-q,y),'miss_opportunity':ci((mat[:,3]-q)*masks['miss'],y)}
    save('ce_headroom',j,out)

for j in '12':run(j)
print('DONE')

"""Post-hoc audit only. Match the rate of switching within each class."""
from selcore import *

for j in '12':
    z=np.load(f'ce_apskew{j}.npz')
    y=z['y'];c=z['decisions'].astype(float);a=z['ap']
    out={}
    for key,idx in [('full',[0]),('held',[1,2])]:
        q=c[:,idx]
        target=a[:,[0,2,1]][:,idx]
        gap=target[:,:,1]-target[:,:,0]
        effect=gap[:,:,None]*q
        residual=q.copy()
        for label in np.unique(y):
            within=y==label
            residual[within]-=q[within].mean(0)
        adjusted=(gap[:,:,None]*residual).mean(1)
        r=effect.mean(1)
        obs=r[:,0]
        paired=adjusted[:,0]-adjusted[:,4:].mean(1)
        out[key]=dict(rate=q.mean((0,1)).tolist(),net=ci(obs,y),above_same_rate=ci(adjusted[:,0],y),
                      mixed_above_same_rate=ci(adjusted[:,4:].mean(1),y),adjusted_difference=ci(paired,y),
                      want_fp=float((gap>0).mean()),won=float((gap[q[:,:,0]>0]>0).mean()),
                      regret_if_switch=float((-obs.clip(max=0)).mean()))
    save('ce_rate',j,out)
print('DONE')

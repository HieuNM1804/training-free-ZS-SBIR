"""Compare self-scored lists against a common, candidate-independent reference set."""
from selall import *
from selindex import Index
@t.inference_mode()
def run(j):
 V,G=loadall(j);m=Index(G);ids=[]
 for batch in V.split(96):
    x=batch.cuda();f=x[:,0];p=x[:,1:];idx,u=m.choose(x)
    pool=(p*f[:,None]).sum(2).argsort(dim=1,descending=True,stable=True)[:,:12]
    r=t.arange(len(x),device='cuda')[:,None];s=x[r,pool+1]@G.T
    mu=s.mean(2);sd=s.std(2);top=s.topk(400,dim=2).values
    ref=(u@m.H.T).topk(400,dim=1).indices;shared=s.gather(2,ref[:,None].expand(-1,12,-1))
    choices=[idx]
    for name,v in [('self256',top[:,:,:256]),('self400',top),('common400',shared)]:
        for score in [v.mean(2)-mu,(v.mean(2)-mu)/sd]:
            k=pool.gather(1,score.argmax(1,True))[:,0];choices.append(k+1)
    ids.append(t.stack(choices,1).cpu())
 ix=t.cat(ids).numpy();z=np.load('pair47_'+j+'.npz');assert digest('pair47_'+j+'.npz') in Path('pair47.log').read_text()
 y=z['y'];a=z['ap'].astype(float);q=np.arange(len(y));p=a[q,ix[:,0]];o={}
 for key,r in zip(['main','self256','self256_z','self400','self400_z','shared400','shared400_z'],ix.T):
    b=a[q,r];o[key]=dict(map=b.mean(),match=(r==ix[:,0]).mean(),delta=ci(p-b,y),lost10=int(sum(b<=a[:,0]-10)))
 assert o['shared400_z']['match']>.999
 save('selqpp',j,o)
init()
for j in '12':run(j)
print('DONE')

from selall import *
@t.inference_mode()
def run(j):
 v,G=loadall(j);mu=G.mean(0);X=G-mu;H=t.nn.functional.normalize(X,dim=1);cov=X.T@X/(len(X)-1)
 ids=[];refs=[];pur=[]
 for b in v.split(128):
    x=b.cuda();p=x[:,1:];f=x[:,0]-mu;sd=((p@cov)*p).sum(-1).sqrt();seeds=(f@G.T).topk(400,1).indices
    near=(p*x[:,:1]).sum(-1).argsort(1,descending=True)[:,:12]
    picks=[];conditions=[]
    for k in [50,100,200,400]:
        u=H[seeds[:,:k]].mean(1);target=(u@H.T).topk(400,1).indices
        for l in [50,100,200,400]:
            r=(p*X[target[:,:l]].mean(1)[:,None]).sum(-1)/sd
            picks.append(near.gather(1,r.gather(1,near).argmax(1,True)))
            conditions.append(r.argmax(1,True))
    ids.append(t.cat(picks+conditions,1).cpu()+1)
 rows=t.cat(ids).numpy();z=np.load('pair47_'+j+'.npz');a=z['ap'].astype(float);y=z['y'];q=np.arange(len(a));out={}
 for i,r in enumerate(rows.T):
    n=[12,49][i//16];k=[50,100,200,400][(i//4)%4];l=[50,100,200,400][i%4]
    out[f'{n}_{k}_{l}']=[a[q,r].mean(),*ci(a[q,r]-a[:,0],y),float((r==rows[:,10]).mean())]
 save('selscale',j,out)
init()
for j in '12':run(j)
print('DONE')

"""Relative probability of a lexical coincidence, with matched sketch controls."""
from arrange_encode import read,data,load
from direct_core import features,labels,post,evaluate,init,save,t,np,verified
from second_order import compare


def blank(v):
    mu,sd=[t.tensor(x,device='cuda') for x in (data.CLIP_MEAN,data.CLIP_STD)]
    color=(1.-mu)/sd
    patch=t.nn.functional.linear(color,v.conv1.weight.sum((2,3))).expand(1,49,-1)
    pos=v.positional_embedding[1:]
    return read(v,t.cat([patch+pos,patch+pos.mean(0)])).double()


def homogeneous(v,files):
    mu,sd=[t.tensor(x,device='cuda') for x in (data.CLIP_MEAN,data.CLIP_STD)]
    from gallery import Images
    z=[]
    for raw in data.threaded_batches(Images(files),256,10,True):
        m=raw.cuda(non_blocking=True).float().mean((1,2))/255
        patches=t.nn.functional.linear((m-mu)/sd,v.conv1.weight.sum((2,3)))
        z.append(read(v,patches[:,None]+v.positional_embedding[1:]))
    return t.cat(z).double()


@t.inference_mode()
def run(j,v,white):
    F,H,Q,B,U,V,hashes=features(j)
    name='arrange'+j+'.npy'
    verified((name,'arrange_encode'))
    X=t.from_numpy(np.load(name)).cuda().double()
    names,L,Y,pi=labels(j)
    from gallery import paths
    gray=homogeneous(v,paths('sketchy_'+j)[3])
    T=U.double()
    P=post(B.double(),T)
    prior=(post(white,T)@P.T).log()
    rows={}
    nulls=[]
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        q,b,c,d=X[sl].unbind(1)
        def score(x):return (post(x,T)@P.T).log()
        main=score(q)
        ref=score(d)
        before=score(q-d)
        h=(post(q,T)/post(d,T))
        h=h/h.sum(1,keepdim=True)
        assert ((h@P.T).log()-before).abs().max()<1e-9
        out=dict(fp=F[sl]@H.T,p376=main,test=main-ref,detail=main-score(b),position=main-score(c),
                 gray=main-score(gray[sl]),white=main-prior[0],constant=main-prior[1],
                 logits=before,opposite=main+ref)
        nulls.append(t.stack([ref.std(1),(ref-prior[1]).std(1),(ref-prior[0]).std(1)],1))
        for k,s in out.items():
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
        if i%4096==0:print('scoring',j,i)
    a={k:t.cat(x).double().numpy() for k,x in rows.items()}
    d=compare(a,Y.cpu().numpy())
    d.update(inputs=hashes,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),
             nulls=t.cat(nulls).mean(0).tolist())
    print(j,{k:np.round(v[:4],3).tolist() for k,v in d['metrics'].items()})
    save('ink_likelihood',j,d)


if __name__=='__main__':
    init()
    v=load()
    w=blank(v)
    for j in '12':run(j,v,w)
    print('DONE')

"""Rank all original photos, controlling outside mass and repeated-name concentration."""
from direct_core import features,post,init,save,t,np,interval,independent,verified,labels
from core_competition import core,Path
from second_order import compare
from challenger_encode import race
from ranking_depth import measure
from optional_names import distribution
from scipy.stats import hypergeom
import time


def reference(p,mask,r,mode):
    c=p[:,mask]
    d=p[:,~mask]
    b=c.sum(1,keepdim=True)
    z=t.empty_like(p)
    if mode=='restart':
        # Block ends on first core, second core or two copies of a non-core name.
        z[:,mask]=c*(2-b)
        z[:,~mask]=d.square()
        z/=z.sum(1,keepdim=True)
    elif mode=='C':
        z=distribution(p,mask,'C')
    elif mode=='single':
        z=distribution(p,mask)
    elif mode in ('mass','sharp'):
        if mode=='sharp':d=d.square()
        m=r[:,~mask].sum(1,keepdim=True)
        z[:,mask]=(1-m)*c/b
        z[:,~mask]=m*d/d.sum(1,keepdim=True)
        assert (z[:,~mask].sum(1,keepdim=True)-m).abs().max()<1e-10
    else:raise ValueError(mode)
    return z


def get(tag,j):
    path=Path('challenger_'+tag+j+'.npy')
    sha=verified((path,'challenger_encode'))
    return t.from_numpy(np.load(path,mmap_mode='c')).cuda(),sha


@t.inference_mode()
def run(j):
    for _ in range(900):
        log=Path('challenger_encode.log').read_text()
        if 'challenger_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-700:])
        time.sleep(2)
    else:raise TimeoutError('encode '+j)
    F,H,Q,B,T,V,hashes=features(j)
    _,mask=core(T.device)
    T=T.double()
    def score(q,b):
        return post(q.double(),T)@race(post(b.double(),T),mask)[0].T
    check=independent(score,Q,B)
    assert max(check['max_abs'])<1e-8
    G=post(B.double(),T)
    r,hashes['test']=get('test',j)
    names,L,Y,pi=labels(j)
    check['replay']=float((r[:11]-race(G[:11],mask)[0]).abs().max())
    assert check['replay']<1e-10
    out={}
    for key in ('fp','p376','test','mass','sharp','restart','C','single','both','reverse','random'):
        if key in ('p376','fp'):P=G
        elif key=='test':P=r
        elif key in ('reverse','random','both'):P,hashes[key]=get(key,j)
        else:
            P=t.empty_like(G)
            for i in range(0,len(B),384):
                sl=slice(i,i+384)
                P[sl]=reference(G[sl],mask,r[sl],key)
        err=float((P.sum(1)-1).abs().max())
        assert P.min()>=0 and err<1e-8
        check[key]=err
        vals=[]
        for i in range(0,len(Q),512):
            sl=slice(i,i+512)
            s=F[sl]@H.T if key=='fp' else post(Q[sl].double(),T)@P.T
            v,_=measure(s[:,pi],L,Y[sl],False)
            vals.append(v)
        out[key]=t.cat(vals).numpy()
        print(j,key,np.round(out[key].mean(0)[:4],3).tolist())
        del P
    y=Y.cpu().numpy()
    th=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    a={k:v[:,[int(j)-1,int(j)+1,4,5,11]] for k,v in out.items()}
    for v in a.values():
        assert np.max(abs(v[:,4]-np.rint(v[:,4])))<1e-9
        v[:,4]=np.rint(v[:,4])
    z=compare(a,y)
    hi=(a['fp'][:,4]>th)&(a['p376'][:,4]==0)
    lo=(a['p376'][:,4]>th)&(a['fp'][:,4]==0)
    assert [int(hi.sum()),int(lo.sum())]==([217,51] if j=='1' else [161,91])
    z['groups']={k:[int(((v[:,4]>th)&m).sum()) for m in (hi,lo)] for k,v in a.items()}
    z['depth']={k:[interval((out['test']-v)[:,i],y) for i in [0,1,8,9]] for k,v in out.items() if k!='test'}
    z['classes']={n:{k:float(v[y==c,0].mean()) for k,v in a.items()} for c,n in enumerate(names)}
    z.update(inputs=hashes,check=check,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated())
    save('challenger',j,z)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

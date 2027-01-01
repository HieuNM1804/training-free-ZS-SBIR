"""Gallery winning terms and the price of including only these addresses."""
from two_word import load_words,local,assess,post,init,save,paths,measure,np,t


def pack(x):
    return (-16*t.log2(x.clamp_min(1e-12))).round().clamp(0,255).byte()


def unpack(x):
    return t.exp2(-x.float()/16)


def coded(weights,words):
    vals,idx=weights[:,words].topk(3,dim=1)
    code=t.cat([idx[:,:2].byte(),pack(vals[:,:2])],1)
    triple=t.cat([idx.byte(),pack(vals.sum(1,True))],1)
    assert code.size(1)==4 and triple.size(1)==4
    assert t.equal(code[:,:2].long(),idx[:,:2])
    return code,triple


def score(q,c):
    a=q[:,c[:,0].long()]
    b=q[:,c[:,1].long()]
    return a*unpack(c[:,2])+b*unpack(c[:,3])


@t.inference_mode()
def run(j):
    V,m,_,G,Q,B,T=load_words(j)
    P,M=local(G,T)
    individual=P.argmax(1).unique()
    del P
    M.square_()
    M.div_(M.sum(1,keepdim=True))
    n,d=M.shape
    top,ids=M.topk(256,1)
    first=ids[:,0].unique()
    second=ids[:,:2].flatten().unique()
    rank=t.full((d,),999,dtype=t.int64,device=G.device)
    rank.scatter_reduce_(0,ids.flatten(),t.arange(256,device=G.device).repeat(n),'amin')
    mx=M.amax(0)
    init_order=mx.argsort(descending=True,stable=True)
    vocab=init_order[rank[init_order].argsort(stable=True)][:256]
    freq=M.mean(0).argsort(descending=True,stable=True)
    code,triple=coded(M,vocab)
    alt,_=coded(M,freq[:256])
    same=(vocab[code[:,0].long()]==ids[:,0])
    same2=(vocab[code[:,1].long()]==ids[:,1])
    out=dict(n=n,device=t.cuda.get_device_name(),individual=len(individual),first=len(first),second=len(second),
              mass_first=float(M[:,first].sum(1).mean()),mass2=float(top[:,:2].sum(1).mean()),
              retained=[int(same.sum()),int((same&same2).sum())],bytes=n*4+len(vocab)*2)
    assert len(first)<=256 and same.all()
    subset={'leaders':first,'popular':freq[:len(first)],'individual':individual,'vocab':vocab,'freq256':freq[:256]}
    bank={k:M[:,h].contiguous() for k,h in subset.items()}
    denom=bank['leaders'].sum(1)
    perm=t.tensor(np.random.default_rng(42).permutation(n),device=G.device)
    _,_,gl,_,Y=paths('sketchy_'+j)
    gl=gl.cuda()[perm]
    rows={}
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        q=post(Q[sl],T)
        y=Y[sl].cuda()
        z=q[:,vocab]
        s={k:q[:,h]@bank[k].T for k,h in subset.items()}
        s.update(dense=q@M.T,first_norm=s['leaders']/denom,
                 one=q[:,ids[:,0]]*top[:,0].half().float(),
                 two=score(z,code),two_freq=score(q[:,freq[:256]],alt),
                 same_weight=z[:,code[:,0].long()]+z[:,code[:,1].long()],
                 ideal=(q[:,ids[:,:2]]*top[:,:2]).sum(2),
                 triple=z[:,triple[:,:3].long()].mean(2)*unpack(triple[:,3]))
        for k,a in s.items():
            rows.setdefault(k,[]).append(measure(a[:,perm],gl,y,j).cpu())
    print(j,out)
    out.update(assess(rows,Y,'two'))
    print(j,{k:round(v[0],3) for k,v in out['metrics'].items()})
    save('census',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

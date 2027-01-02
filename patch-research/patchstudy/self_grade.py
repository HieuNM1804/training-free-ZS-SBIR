"""Frozen scores over the entire candidate set. Only the evaluator reads benchmark labels."""
from direct_ablation import grade,record,earlier,deltas,main
from self_encode import PATHS,PAIRS,MODES,read,paths,Images,verified,t,np,time


def score(x,h):
    return {k:x[:,a].contiguous()@h[:,b].contiguous().T for k,(a,b) in PAIRS.items()}


def verify(j,m,ref,n=8):
    _,g,_,s,_=paths('sketchy_'+j)
    def encode(ds,idx):
        z=Images([ds[i] for i in idx])
        return read(m,t.stack([z[i] for i in range(len(idx))]).cuda())[0]
    def calc(iq,ig):
        return t.stack(list(score(encode(s,iq),encode(g,ig)).values()),1)
    iq=np.linspace(0,len(s)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    v=t.stack([r[iq] for r in ref.values()],1)
    high=v.argmax(2).flatten().tolist()
    k=len(high)
    a=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    pair=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[a-pair.diagonal(dim1=0,dim2=2).T,pair-v[:,:,ig],pair-c[:n,:,k:k+n].flip([0,2]),
            pair-c[:n,:,k+n:].flip(0),pair[:3]-c[n:,:,k+n:],pair-d[:,:,k:],d-v[:,:,high+ig],
            pair-e[n:],pair-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(PAIRS,mx.tolist())),higher=(v.amax(2)>v[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
                pairs=n,tol=2.e-4)


def run(j,m):
    start=time.monotonic()
    sha={}
    enc=earlier(j,sha,'self_encode')
    prev=earlier(j,sha,'routing_grade')
    assert tuple(enc['keys'])==MODES
    def get(tag,f,log):
        name='self_'+tag+j+'.npy'
        sha[name]=verified((name,'self_encode'))
        sha[f]=verified((f,log))
        assert sha[name]==enc['files'][tag]['sha']
        assert sha[f]==enc['inputs'][f]==prev['inputs'][f]
        x=np.load(name)
        old=np.load(f,mmap_mode='r')
        old=old[:,0] if tag=='sketch' else old.T
        assert abs(x[:,0]-old).max()<2.e-4
        x[:,0]=old
        return t.tensor(x,device='cuda')
    x=get('sketch','ce_tokens'+j+'.npy','ce_tokens')
    h=get('photo','photo'+j+'.npy','gallery_fp')
    s=score(x,h)
    ck=verify(j,m,s)
    print(j,'locked',max(ck['max_abs'].values()),flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    del s
    assert abs(np.subtract(metrics['fp'],prev['metrics']['fp'])).max()<1.e-7
    y=Y.cpu().numpy()
    fp={k:deltas(maps[k]-maps['fp'],y) for k in PAIRS if k!='fp'}
    qk={k+'_'+i:deltas(maps[k+'_'+i]-maps['qk_'+i],y) for k in PATHS[1:] for i in ('sketch','photo','both')}
    diag={k:deltas(maps[k+'_both']-maps['diag_'+k],y) for k in PATHS}
    print(j,'replaying KD',len(PAIRS),flush=True)
    record('self_grade',j,sha,ck,metrics,rows,ranks,L,Y,start,vs_fp=fp,vs_qk=qk,vs_diagonal=diag,
           modes=MODES,pairs=PAIRS,encode_workers=enc['workers'])


if __name__=='__main__':main(run)

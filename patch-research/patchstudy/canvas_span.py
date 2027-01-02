"""Test blank-paper directions against a dimension-matched permutation, with all photos independent."""
from matched_margins import draw,bootstrap
from fp_reflect_encode import tokens,Readouts,load,paths,Images
from matched_grade import Interior,variants,family,cv2,means
from direct_core import init,features,t,np,labels,interval,post,verified,save
from ranking_depth import measure
from direct_verify import replay
from pathlib import Path
import hashlib,time,json

KEYS=('fp_raw','fp_four','subtract','axis','permuted','span_raw','span_four')


def basis(model):
    empty=t.full((1,224,224,3),255,device='cuda',dtype=t.uint8)
    bank=tokens(model,empty)[0].double()
    _,sv,V=t.linalg.svd(bank,full_matrices=False)
    assert sv[-1]>1.e-7*sv[0]
    assert (bank-bank@V.T@V).abs().max()<1.e-11
    perm=t.tensor(np.random.default_rng(42).permutation(512),device=V.device)
    return bank[:1],V,V[:,perm],sv


def project(x,V):
    z=x.double()
    w=z-(z@V.T)@V
    return t.nn.functional.normalize(w,dim=-1).float()


def score(u,h,b):
    r,V,Q,_=b
    x=u[:,:,0]
    out=means(x)
    fixed=out['four']@h.T
    z=means(project(x,V))
    p=project(h,V)
    def drop(B):
        return means(project(x,B))['four']@project(h,B).T
    return dict(fp_raw=out['raw']@h.T,fp_four=fixed,subtract=fixed-(r.float()@h.T),
                axis=drop(r/r.norm()),permuted=drop(Q),span_raw=z['raw']@p.T,span_four=z['four']@p.T)


def verify(j,m,u,H,b,n=10):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        h=tokens(m,t.stack([Images(g)[i] for i in ig]).cuda())[:,0]
        pred=score(variants(m.v,raw,a),h,basis(m))
        return t.stack([pred[k] for k in KEYS],1)
    iq=np.linspace(0,len(u)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(H)-1,n,dtype=int)+9)%len(H)).tolist()
    r=score(u[iq],H,b)
    ref=t.stack([r[k] for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    a=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    pair=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[a-pair.diagonal(dim1=0,dim2=2).T,pair-ref[:,:,ig],pair-c[:n,:,k:k+n].flip([0,2]),
            pair-c[:n,:,k+n:].flip(0),pair[:3]-c[n:,:,k+n:],pair-d[:,:,k:],d-ref[:,:,high+ig],
            pair-e[n:],pair-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
        pairs=n,tol=2.e-4,rank=len(b[1]),singular_limits=b[3][[0,-1]].tolist())


def lock(j,m):
    _,H,_,B,T,_,sha=features(j)
    file='matched'+j+'.npy'
    sha[file]=verified((file,'matched_encode'))
    u=t.tensor(np.load(file),device=H.device)
    b=basis(m)
    ck=verify(j,m,u,H,b)
    print(j,'pixel',ck,flush=True)
    P=post(B.double(),T.double())
    s=score(u,H,b)
    # P376 is only for replay and cohort definitions.
    w=P.new_empty(len(u),len(H))
    for i in range(0,len(u),384):
        z=slice(i,i+384)
        w[z]=family(u[z],T.double())[1]['four']@P.T
    s['p376_log']=w.log()
    old='matched_margins_'+j+'.json'
    sha[old]=verified((old,'matched_margins'))
    prev=json.loads(Path(old).read_bytes())
    assert hashlib.sha256(s['p376_log'].cpu().numpy()).hexdigest()==prev['check']['locked']['p376_log']
    assert all(x.isfinite().all() for x in s.values())
    print(j,'scores locked',flush=True)
    return s,sha,ck,prev


def matched(s,r,Y,L,pi,prev):
    rank=t.round((1-r.double().cuda())*(len(L)+1)).int()
    top=t.empty((len(Y),200),device='cuda',dtype=t.long)
    qi,gi=t.where(rank<=200)
    assert len(qi)==len(Y)*200
    top[qi,rank[qi,gi].long()-1]=gi
    G=L[pi.argsort()]
    m=draw(-s['p376_log'],pi[top],rank[:,pi.argsort()].contiguous(),Y,G)
    digest=hashlib.sha256(m.cpu().numpy()).hexdigest()
    assert digest==prev['sha']
    a,b,h,l,_=m.T
    assert (Y[a]==G[l]).all() and (Y[b]==G[h]).all()
    values={}
    for k,v in s.items():
        x=v[a,l].double()-v[a,h].double()
        y=v[b,h].double()-v[b,l].double()
        values[k]=t.stack([50+50*x.sign(),50+50*y.sign(),50+25*(x.sign()+y.sign()),50+50*(x+y).sign()],1)
    for k in ('fp_four','axis','permuted','subtract'):
        values['vs_'+k]=values['span_four']-values[k]
    X=t.cat(list(values.values()),1).cpu().numpy()
    bounds,J=bootstrap(X,Y[a].cpu().numpy(),Y[b].cpu().numpy(),int(Y.max())+1)
    rows={k:dict(zip(('repair','retain','balanced','assignment'),bounds[4*i:4*i+4])) for i,k in enumerate(values)}
    assert abs(rows['fp_four']['balanced'][0]-prev['groups']['all']['stats']['fp_four']['balanced'][0])<1.e-7
    return dict(sha=digest,n=len(a),stats=rows,valid=J)


@t.inference_mode()
def run(j,m):
    start=time.monotonic()
    s,sha,ck,prev=lock(j,m)
    _,L,Y,pi=labels(j)
    rows,ranks,metrics,maps={},{},{},{}
    for k,v in s.items():
        packs=[measure(a[:,pi],L,b,True) for a,b in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(items) for items in zip(*packs)]
        c=int(j)-1
        maps[k]=rows[k][:,[c,c+2,4,5,11]].numpy()
        metrics[k]=maps[k].mean(0).tolist()
        print(j,k,metrics[k],flush=True)
    for k,old in [('fp_raw','fp'),('fp_four','fp_four'),('p376_log','p376_log')]:
        assert abs(np.subtract(metrics[k],prev['metrics'][old])).max()<1.e-7
    y=Y.cpu().numpy()
    comp=[('span_four',k) for k in KEYS[:-1]+('p376_log',)]+[('span_raw','fp_raw')]
    effects={p+'_vs_'+k:[interval(z,y) for z in (maps[p]-maps[k]).T] for p,k in comp}
    shorts=matched(s,ranks['p376_log'],Y,L,pi,prev)
    print(j,'matched',{k:round(v['balanced'][0],4) for k,v in shorts['stats'].items()},flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('canvas_span',j,dict(metrics=metrics,effects=effects,matched=shorts,check=ck,inputs=sha,kd=kd,
         seed=42,seconds=time.monotonic()-start,workers=len(ranks),device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    m=Readouts(load())
    for j in '12':run(j,m)
    print('DONE')

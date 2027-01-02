"""Small independent score ablations. Compare with a full pixel replay and the KD evaluator."""
from fp_reflect_encode import tokens,Readouts,load,paths,Images
from matched_grade import Interior,variants,cv2,means
from direct_core import init,t,np,labels,interval,verified,save
from ranking_depth import measure
from direct_verify import replay
from pathlib import Path
import time,json


def verify(j,m,u,H,ref,score,build,n=10):
    _,g,_,s,_=paths('sketchy_'+j)
    keys=list(ref)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        h=tokens(m,t.stack([Images(g)[i] for i in ig]).cuda())[:,0]
        pred=score(variants(m.v,raw,a),h,build(m))
        return t.stack([pred[k] for k in keys],1)
    iq=np.linspace(0,len(u)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(H)-1,n,dtype=int)+9)%len(H)).tolist()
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
    return dict(max_abs=dict(zip(keys,mx.tolist())),higher=(v.amax(2)>v[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
                pairs=n,tol=2.e-4)


def inputs(j):
    a,b='matched'+j+'.npy','photo'+j+'.npy'
    sha={a:verified((a,'matched_encode')),b:verified((b,'gallery_fp'))}
    return t.tensor(np.load(a),device='cuda'),t.tensor(np.load(b).T.copy(),device='cuda'),sha


def grade(j,s):
    _,L,Y,pi=labels(j)
    rows,ranks,metrics,maps={},{},{},{}
    for k,v in s.items():
        packs=[measure(a[:,pi],L,b,True) for a,b in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(items) for items in zip(*packs)]
        c=int(j)-1
        maps[k]=rows[k][:,[c,c+2,4,5,11]].numpy()
        metrics[k]=maps[k].mean(0).tolist()
        print(j,k,*(round(i,6) for i in metrics[k]),flush=True)
    return rows,ranks,metrics,maps,L,Y


def deltas(d,y):
    return [interval(z,y) for z in d.T]


def earlier(j,sha,tag):
    name=tag+'_'+j+'.json'
    sha[name]=verified((name,tag))
    return json.loads(Path(name).read_bytes())


def record(tag,j,sha,ck,metrics,rows,ranks,L,Y,start,**kw):
    kd=replay(j,rows,ranks,L,Y)
    save(tag,j,dict(metrics=metrics,check=ck,inputs=sha,kd=kd,seed=42,seconds=time.monotonic()-start,
          workers=min(9,len(ranks)),device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),**kw))


def main(fn):
    init()
    cv2.setNumThreads(1)
    m=Readouts(load())
    with t.inference_mode():
        for j in '12':fn(j,m)
    print('DONE')

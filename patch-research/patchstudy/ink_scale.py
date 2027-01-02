"""All pair scores are fixed before linking redraws. Geometry is read only by the evaluator."""
from matched_grade import load,cv2,family,verify,photo_codes,Images,paths
from direct_core import init,save,verified,t,np,features,labels,post,interval
from direct_verify import replay
from ranking_depth import measure
from gap_bound import limits
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time,itertools,json,math,hashlib


def geometry(files):
    ds=Images(files)
    def measure_ink(i):
        rgb=ds[i].numpy()
        black=rgb.astype('int32').sum(2)<383
        p=int(np.diff(black,axis=0).sum()+np.diff(black,axis=1).sum())
        y,x=np.where(black)
        if not len(x):return [p,0,0,0,0,0,0]
        h,w=np.ptp(y)+1,np.ptp(x)+1
        scale=math.sqrt(float(w*h))
        # Count 4-connected white components unable to reach a padded exterior.
        regions,_,stats,_=cv2.connectedComponentsWithStats(
            np.pad((~black).astype('uint8'),1,constant_values=1),connectivity=4)
        holes=stats[2:,cv2.CC_STAT_AREA]
        assert len(holes)==regions-2
        return [p,scale,p/scale,len(holes),h,w,holes.sum()]
    with ThreadPoolExecutor(10) as pool:
        return np.array(list(pool.map(measure_ink,range(len(ds)))),dtype=np.float64)


def same_source(files,y,v,ap,upp):
    sources={}
    for i,f in enumerate(files):
        sources.setdefault((f.parent.name,f.stem.rsplit('-',1)[0]),[]).append(i)
    group,i,k=np.array([(u,i,k) for u,g in enumerate(sources.values()) for i,k in itertools.combinations(g,2)]).T
    assert np.array_equal(y[i],y[k])
    p,s,d,l,h,w,_=v.T
    assert np.abs(s*d-p).max()<1.e-7
    ok=(p[i]>0)&(p[k]>0)
    def close(x):return np.maximum(x[i],x[k])<=1.05*np.minimum(x[i],x[k])
    def opp(a,b):return (a[i]-a[k])*(b[i]-b[k])<0
    tests={'P':(p,ok),'S':(s,ok),'D':(d,ok),'holes':(l,ok),
           'S_at_D':(s,close(d)),'D_at_S':(d,close(s)),'D_at_HW':(d,close(h)&close(w)),
           'S_vs_D':(s,opp(s,d)),'D_vs_S':(d,opp(s,d)),'P_vs_S':(p,opp(p,s)),
           'P_vs_D':(p,opp(p,d)),'holes_at_S':(l,close(s)),
           'holes_at_SD':(l,close(s)&close(d)),'D_at_S_holes':(d,close(s)&(l[i]==l[k]))}
    out={}
    for name,(a,m) in tests.items():
        take=ok&m&(a[i]!=a[k])
        if not take.any():continue
        _,f,g=np.unique(group[take],return_index=True,return_inverse=True)
        x,z=i[take],k[take]
        sign=np.sign(a[x]-a[z])
        def avg(v):return np.bincount(g,v)/np.bincount(g)
        def pair(b):return avg(sign*(b[x]-b[z]))
        yy=y[x[f]]
        out[name]=dict(n=len(x),sources=len(f),classes=len(np.unique(yy)),
            delta={key:interval(pair(b),yy) for key,b in ap.items()},
            after_oracle={key:interval(pair(b),yy) for key,b in upp.items()},
            qdiff={k:interval(pair(a),yy) for k,a in dict(P=p,S=s,D=d,L=l).items()})
    return out


@t.inference_mode()
def run(j,model):
    t0=time.monotonic()
    _,H,_,B,T,_,sha=features(j)
    src='matched'+j+'.npy'
    sha[src]=verified((src,'matched_encode'))
    u=t.as_tensor(np.load(src),device=T.device)
    T=T.double()
    P=post(B.double(),T)
    ck=verify(j,model,u,H,P,T,photo_codes(P))
    print(j,'pixels',max(ck['max_abs'].values()),flush=True)
    keys=('fp_raw','fp_four','p376_raw','p376_four')
    S={k:H.new_empty(len(u),len(H),dtype=t.float64 if k.startswith('p376') else t.float32) for k in keys}
    for i in range(0,len(u),384):
        z=slice(i,i+384)
        f,q=family(u[z],T)
        for k in ('raw','four'):
            S['fp_'+k][z]=f[k]@H.T
            S['p376_'+k][z]=q[k]@P.T
    del P
    print(j,'fixed',flush=True)
    names,L,Y,pi=labels(j)
    files=paths('sketchy_'+j)[3]
    rows,ranks,up={},{},{}
    col=int(j)-1
    for k,w in S.items():
        chunks=[measure(x[:,pi],L,z,True) for x,z in zip(w.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*chunks)]
        if k.startswith('p376'):
            up[k]=t.cat([limits(x[:,pi].log(),z[:,None]==L[None],math.log(1.25),len(L) if j=='1' else 200)[:,1]
                         for x,z in zip(w.split(256),Y.split(256))]).cpu().numpy()
    del S
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    ap={k:v[:,0] for k,v in maps.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    def read(tag):
        fn=tag+'_'+j+'.json'
        sha[fn]=verified((fn,tag))
        return json.loads(Path(fn).read_bytes())
    prev=read('matched_grade')
    bd=read('gap_bound')
    ck['previous']=max(float(abs(np.subtract(means[k],prev['metrics'][k])).max()) for k in keys)
    ck['bound']=max(abs(float(up[k].mean())-bd['diagnostic_only'][k[5:]]['1.25']['upper']) for k in up)
    assert max(ck['previous'],ck['bound'])<1.e-7
    grid=geometry(files)
    sha['geometry']=hashlib.sha256(grid.tobytes()).hexdigest()
    src='strength'+j+'.npz'
    sha[src]=verified((src,'ink_strength_encode'))
    previous=np.load(src)['features'][:,0]
    assert np.array_equal(grid[:,0],previous[:,0])
    y=Y.cpu().numpy()
    groups=same_source(files,y,grid,ap,up)
    old=read('ink_strength_grade')
    ck['P']=max(abs(groups['P']['delta'][k+'_raw'][0]-old['analysis'][k]['source']['P']['delta'][0])
                for k in ('fp','p376'))
    assert ck['P']<.001
    for k in ('P','D_at_S','S_at_D','D_vs_S','holes_at_SD'):
        a=groups[k]
        print(j,k,a['n'],{b:round(v[0],3) for b,v in a['delta'].items()},flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('ink_scale',j,dict(metrics=means,groups=groups,kd=kd,check=ck,inputs=sha,
        P_S_D_L_H_W_area=grid.mean(0).tolist(),seconds=time.monotonic()-t0,workers={'rgb':10,'kd':4},
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=load()
    for j in '12':run(j,model)
    print('DONE')

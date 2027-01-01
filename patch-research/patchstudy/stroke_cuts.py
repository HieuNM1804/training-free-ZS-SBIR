"""Pad the entire original sketch, no cyclic cut, no resampling of pixels."""
from arrange_encode import read,data,load,paths,Images
from direct_core import features,labels,post,evaluate,init,save,t,np,interval
from second_order import compare
from scipy.stats import hypergeom
from itertools import combinations
import torch.nn.functional as fn
import time,hashlib
from pathlib import Path


def grids(raw,top=8):
    pos=[]
    cnt=[]
    for i,j in [(top,top),(top,32-top),(32-top,top),(32-top,32-top),(16,16)]:
        a=fn.pad(raw,(j,32-j,i,32-i),value=255)
        y=(a.mean(1)<128)
        c=((y[:,31:224:32]&y[:,32:225:32]).sum((1,2))+
           (y[:,:,31:224:32]&y[:,:,32:225:32]).sum((1,2)))
        cnt.append(c)
        pos.append(a)
    return t.cat(pos),t.stack(cnt,1)


def encode(v,files):
    t0=time.monotonic()
    mu,sd=[t.tensor(x,device='cuda')[:,None,None] for x in (data.CLIP_MEAN,data.CLIP_STD)]
    pos=v.positional_embedding[1:].T.reshape(1,768,7,7)
    pos=fn.interpolate(pos,(8,8),mode='bicubic',align_corners=False).flatten(2).transpose(1,2)
    codes=[]
    nums=[]
    for raw in data.threaded_batches(Images(files),96,10,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()
        pad,n=grids(x)
        tok=v.conv1((pad/255-mu)/sd).flatten(2).transpose(1,2)
        z=read(v,tok+pos)
        if not codes:
            for a,(i,j) in zip(pad.chunk(5),[(8,8),(8,24),(24,8),(24,24),(16,16)]):
                assert t.equal(a[:,:,i:i+224,j:j+224],x)
            ref=(read(v,tok[:1]+pos)-z[:1]).abs().max().item()
            assert ref<1e-4
        codes.append(t.stack(z.chunk(5),1))
        nums.append(n)
        if len(codes)%50==0:print(len(codes)*96,'after',round(time.monotonic()-t0,1))
    return t.cat(codes),t.cat(nums),ref,time.monotonic()-t0


def analyze(d,num,lead,y):
    out={}
    rows=t.arange(len(d),device=d.device)
    lo=num[:,:4].argmin(1)
    hi=num[:,:4].argmax(1)
    ap=d[:,:,0]
    ties=(lo==hi)
    agree=[]
    flips=[]
    for a,b in combinations(range(4),2):
        good=t.sign((num[:,a]-num[:,b])*(ap[:,b]-ap[:,a]))
        agree.append(t.where(num[:,a]!=num[:,b],50+50*good,t.nan))
        flips.append((lead[:,a]!=lead[:,b]).double()*100)
    acc=t.stack(agree,1).nanmean(1)
    out.update(tied=int(ties.sum()),cut_min=float(num[rows,lo].double().mean()),cut_max=float(num[rows,hi].double().mean()),
               concordance=interval(acc[~ties].cpu().numpy(),y[~ties.cpu().numpy()]),
               switches=interval(t.stack(flips,1).mean(1).cpu().numpy(),y))
    return out,dict(low=d[rows,lo],high=d[rows,hi],uniform=d[:,:4].mean(1),
                    ceiling=d[rows,ap[:,:4].argmax(1)],center=d[:,4])


@t.inference_mode()
def run(v,j):
    F,H,Q,B,T,V,hashes=features(j)
    names,L,Y,pi=labels(j)
    files=paths('sketchy_'+j)[3]
    X,num,err,sec=encode(v,files)
    f=Path('cut_features'+j+'.npz')
    assert not f.exists()
    np.savez(f,x=X.cpu().numpy(),n=num.cpu().numpy())
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    print('encoded',j,sec,sha)
    T=T.double()
    P=post(B.double(),T)
    rows={}
    leaders=[]
    for i in range(0,len(Q),256):
        sl=slice(i,i+256)
        z=post(X[sl].flatten(0,1).double(),T).reshape(-1,5,len(T))
        leaders.append(z.argmax(2))
        s={'base':post(Q[sl].double(),T)@P.T,'fp':F[sl]@H.T,'mean':z[:,:4].mean(1)@P.T}
        for b in range(5):s[str(b)]=z[:,b]@P.T
        for k,a in s.items():
            rows.setdefault(k,[]).append(evaluate(a[:,pi],L,Y[sl],j))
    r={k:t.cat(a).double() for k,a in rows.items()}
    y=Y.cpu().numpy()
    out,extra=analyze(t.stack([r[str(i)] for i in range(5)],1),num,t.cat(leaders),y)
    r.update(extra)
    a={k:v.cpu().numpy() for k,v in r.items()}
    out.update(compare(a,y,'low'))
    cut=hypergeom.ppf(.95,len(L),np.bincount(L.cpu().numpy()),200)[y]
    mask=(a['fp'][:,4]>cut)&(a['base'][:,4]==0)
    out.update(device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),seconds=sec,
        workers=10,max_err=err,sha=sha,recovered={k:int((v[mask,4]>0).sum()) for k,v in a.items() if k!='uniform'})
    print(j,out['concordance'],out['switches'],{k:round(b[0],3) for k,b in out['metrics'].items()})
    save('stroke_cuts',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')

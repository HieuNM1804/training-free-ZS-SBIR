"""A one-sketch ink mass transfer keeping the binary support and spatial frame unchanged."""
from fill_choice_encode import Images,paths,data,load,visual
from direct_core import init,save,verified,t,np
from pathlib import Path
import hashlib,time

VIEWS=('orig','test','binary','soft','half')


def edge(s):
    # [batch, view, y, x], blackness in [0,1].
    perim=t.zeros(s.shape[:2],device=s.device,dtype=t.int64)
    side=t.zeros_like(perim,dtype=t.float64)
    within=side.clone()
    total=side.clone()
    for dim in (2,3):
        jump=t.diff(s,dim=dim).abs()
        changed=t.diff(s>=.5,dim=dim)
        perim+=changed.sum((2,3))
        side+=(jump*changed).sum((2,3))
        within+=(jump*~changed).sum((2,3))
        total+=jump.sum((2,3))
    C=side/perim.clamp_min(1)
    assert (total-C*perim-within).abs().max()<1.e-8
    return t.stack([perim,C,within,total,s.sum((2,3))],-1)


def render(raw):
    mono=(raw==raw[:,:,:,:1]).flatten(1).all(1)
    s=(255.-raw.double().mean(3))/255.
    B=s>=.5
    def su(z):return z.sum((1,2),keepdim=True)
    cap=(1-s)*B
    rest=s*~B
    A,D=su(cap),su(rest)
    z=t.minimum(A,D)
    test=s+cap*(z/A.clamp_min(1e-14))-rest*(z/D.clamp_min(1e-14))
    soft=t.where((s>0)&(s<1),s*.5+.25,s)
    m=t.stack([s,test,B.double(),soft,(s+B)*.5],1)
    m=t.where(mono[:,None,None,None],m,s[:,None])
    assert m.min()>-1.e-12 and m.max()<=1+1.e-12
    assert t.equal(m>=.5,B[:,None].expand_as(m))
    stats=edge(m)
    assert t.equal(stats[:,:,0],stats[:,:1,0].expand(-1,len(VIEWS)))
    assert (stats[:,0,4]-stats[:,1,4]).abs().max()<1e-8
    assert (stats[:,0,1]-stats[:,1,1]).max()<1e-10
    assert t.equal(m.float()>=.5,B[:,None].expand_as(m))
    # Match the existing uint8 / 255 preprocessing for the unchanged view.
    changed=(255*(1-m[:,1:])).clamp(0,255).float().unsqueeze(-1)
    stack=t.cat([raw[:,None].float(),t.where(mono[:,None,None,None,None],changed,raw[:,None].float())],1)
    return stack,stats,mono


def extract(v,raw):
    x,a,mono=render(raw)
    f,q=visual(v,x.flatten(0,1))[:2]
    return t.stack([f,q],1).reshape(len(raw),len(VIEWS),2,512),a,mono


@t.inference_mode()
def run(v,j):
    start=time.monotonic()
    files=paths('sketchy_'+j)[3]
    a,b,c='ce_tokens'+j+'.npy','p376_ce'+j+'.npz','focus'+j+'.npz'
    ref={file:verified((file,tag)) for file,tag in [(a,'ce_tokens'),(b,'ce_language'),(c,'focus_encode')]}
    orig=np.stack([np.load(a,mmap_mode='r')[:,0],np.load(b)['q']],1)
    amounts=np.load(c)['inputs'][:,2]*1024
    h=hashlib.sha256()
    n=0
    out=[]
    for raw in data.threaded_batches(Images(files),64,10,True):
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        r=extract(v,x)
        if n==0:
            pair=extract(v,x[:1])
            alone=[float((u[:1]-p).abs().max()) for u,p in zip(r[:2],pair[:2])]
            assert max(alone)<1.e-4
        out.append(r)
        n+=len(x)
        if n%4096==0:print(j,n,round(time.monotonic()-start,2))
    u,stats,mono=[t.cat(q).cpu().numpy() for q in zip(*out)]
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(orig)
    err=float(np.max(abs(orig-u[:,0])))
    diff=float(np.max(abs(stats[:,0,3]-amounts)))
    assert err<1e-4 and diff<.1,(err,diff)
    file=Path('strength'+j+'.npz')
    assert not file.exists()
    np.savez(file,values=u,features=stats)
    with file.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    print(j,sha,err,diff,stats.mean(0))
    save('ink_strength_encode',j,dict(n=n,rgb=h.hexdigest(),inputs=ref,sha=sha,err=err,Tdiff=diff,
        means=stats.mean(0).tolist(),views=VIEWS,alone=alone,mass=float(abs(stats[:,0,4]-stats[:,1,4]).max()),
        nonmono=int((~mono).sum()),zero=int((stats[:,0,0]==0).sum()),workers=10,
        seconds=time.monotonic()-start,device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')

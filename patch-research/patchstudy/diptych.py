"""Do separate inputs or their interaction explain the 'same kind' text margin? Evaluation only."""
from panel_pairs import t,np,init,save,verified,interval,load,paths,Images,data,C,cv2
from visual import Transformer,LayerNorm
from torch.nn.functional import normalize
from pathlib import Path
import hashlib,time,os,json

# OpenAI CLIP simple_tokenizer.SimpleTokenizer().encode, excluding the boundary tokens.
SENTENCES={
    'a drawing and a photo of the same kind of object.':[320,3610,537,320,1125,539,518,2208,3044,539,14115,269],
    'a drawing and a photo of different kinds of objects.':[320,3610,537,320,1125,539,2731,14879,539,13770,269]}
KEYS=('joint','unary','interaction','native224','fp224','fp_four')


def text_direction():
    p=Path(os.environ['FP_CLIP'])
    with p.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==C['checkpoint']
    w=t.jit.load(str(p),map_location='cpu').state_dict()
    enc=Transformer(512,12,8,t.full((77,77),-t.inf).triu_(1))
    enc.load_state_dict({k[12:]:v for k,v in w.items() if k.startswith('transformer.')})
    ln=LayerNorm(512)
    ln.load_state_dict({k[9:]:v for k,v in w.items() if k.startswith('ln_final.')})
    enc=enc.cuda().eval().requires_grad_(False)
    ln=ln.cuda().eval().requires_grad_(False)
    ids=t.zeros(2,77,dtype=t.long,device='cuda')
    for i,x in enumerate(SENTENCES.values()):
        ids[i,:len(x)+2]=t.tensor([49406,*x,49407],device='cuda')
    x=w['token_embedding.weight'].float().cuda()[ids]+w['positional_embedding'].float().cuda()
    proj=w['text_projection'].float().cuda()
    h=enc(x.transpose(0,1)).transpose(0,1)
    a=normalize(ln(h)[t.arange(2,device='cuda'),ids.argmax(1)]@proj)
    assert t.isfinite(a).all()
    print('prompt cosine',float(a[0]@a[1]),flush=True)
    return a[0]-a[1]


def reduce(x):
    return t.nn.functional.interpolate(x.permute(0,3,1,2).contiguous().float()/255,size=(96,96),
                                     mode='bilinear',align_corners=False,antialias=True)


def dual(model,d,s,g):
    # Side-by-side photo and drawing on separate 3x3 token blocks. No patch sees both.
    assert len(s)==len(g)
    mu,sd=[t.tensor(z,device=s.device)[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    canvas=s.new_ones(2,len(s),3,224,224)
    canvas[0,:,:,64:160,0:96]=s
    canvas[0,:,:,64:160,128:224]=g
    canvas[1,:,:,64:160,0:96]=g
    canvas[1,:,:,64:160,128:224]=s
    z=normalize(model((canvas.flatten(0,1)-mu)/sd))
    return (z@d).view(2,-1).mean(0)


def pair(model,d,s,g):
    white=t.ones_like(s)
    z=dual(model,d,s,g)
    unary=dual(model,d,s,white)+dual(model,d,white,g)-dual(model,d,white,white)
    return t.stack([z,unary,z-unary],1)


def panels(files,ids):
    used,inv=np.unique(ids,return_inverse=True)
    ds=Images([files[k] for k in used])
    bank=t.cat([reduce(z.cuda(non_blocking=True)) for z in data.threaded_batches(ds,192,8,True)])
    return bank,t.as_tensor(inv,device='cuda'),used


def evaluate(model,d,s,g,qi,gi):
    def unary(x):
        return t.cat([dual(model,d,v,t.ones_like(v)) for v in x.split(192)])
    a,b=unary(s),unary(g)
    white=s.new_ones(1,3,96,96)
    base=dual(model,d,white,white)[0]
    both=t.cat([dual(model,d,s[v],g[w]) for v,w in zip(qi.split(192),gi.split(192))])
    separate=a[qi]+b[gi]-base
    return t.stack([both,separate,both-separate],1)


def verify(model,d,files,gallery,qi,gi,output,n=10):
    sel=np.linspace(0,len(qi)-1,n,dtype=int)
    iq=qi[sel].tolist()
    ig=gi[sel].tolist()
    top=output[:,2].argmax().item()
    mx=int(gi[top])
    def calc(A,B):
        def raw(F,z):
            ds=Images([F[k] for k in z])
            return reduce(t.stack([ds[i] for i in range(len(ds))]).cuda())
        s=raw(files,A)
        g=raw(gallery,B)
        return pair(model,d,s,g)
    solo=t.cat([calc([a],[b]) for a,b in zip(iq,ig)])
    both=calc(iq,ig)
    rev=calc(iq[::-1]+iq,ig[::-1]+ig)
    extra=calc(iq+iq,ig+[mx]*n)
    others=calc(iq+iq[::-1],ig+ig)
    diff=[solo-both,both-output[sel],both-rev[:n].flip(0),both-rev[n:],both-extra[:n],both-others[:n]]
    maximum=t.stack([z.abs().amax(0) for z in diff]).amax(0)
    assert float(maximum.max())<2.e-4
    return dict(n=n,tolerance=2.e-4,max_abs=maximum.tolist())


def summary(x,y):
    wrong=x[:,0]-x[:,1]
    right=x[:,2]-x[:,3]
    fixed=(1+np.sign(wrong))*50.
    retained=(1+np.sign(right))*50.
    balanced=(fixed+retained)/2
    d=dict(repair=fixed,retain=retained,balanced=balanced)
    return dict(n=len(y),classes=int(len(np.unique(y))),
        scores={name:{k:interval(v[:,i],y) for k,v in d.items()} for i,name in enumerate(KEYS)},
        contrasts={name:interval(balanced[:,2]-balanced[:,i],y) for i,name in enumerate(KEYS) if i!=2})


@t.inference_mode()
def run(j,v,d):
    start=time.monotonic()
    fn='pair_panels'+j+'.npz'
    files={fn:'panel_pairs','panel_pairs_'+j+'.json':'panel_pairs','native_ce'+j+'.npz':'ce_native',
            'photo'+j+'.npy':'gallery_fp','ce_tokens'+j+'.npy':'ce_tokens','matched'+j+'.npy':'matched_encode'}
    sha={p:verified((p,l)) for p,l in files.items()}
    prev=json.loads(Path('panel_pairs_'+j+'.json').read_bytes())
    assert sha[fn]==prev['sha']
    with np.load(fn) as z:
        a,b=z['examples'],z['blank']
    names,photos,gl,sketches,yl=paths('sketchy_'+j)
    qi=np.r_[a[:,0].astype(int).repeat(4),b[:,0].repeat(2)]
    gi=np.r_[a[:,2:6].astype(int).flatten(),b[:,1:].flatten()]
    s,qix,_=panels(sketches,qi)
    g,gix,_=panels(photos,gi)
    print(j,'loaded',s.shape,g.shape,len(qi),flush=True)
    output=evaluate(v,d,s,g,qix,gix)
    checks=verify(v,d,sketches,photos,qi,gi,output)
    print(j,'pixels',checks,flush=True)
    with np.load('native_ce'+j+'.npz') as z:f,h=z['q'],z['g']
    H=np.load('photo'+j+'.npy').T
    F=np.load('ce_tokens'+j+'.npy',mmap_mode='r')[:,0]
    U=np.load('matched'+j+'.npy',mmap_mode='r')[:,:,0].mean(1)
    def dot(x,w):return np.einsum('ij,ij->i',x[qi],w[gi],dtype=np.float64)
    vals=np.column_stack([output.cpu().numpy(),dot(f,h),dot(F,H),dot(U,H)])
    sha['answers']=hashlib.sha256(vals.tobytes()).hexdigest()
    assert np.isfinite(vals).all()
    # Ground truth is used to orient differences only after every independent score is fixed.
    assert (yl.numpy()[qi[::2]]==gl.numpy()[gi[::2]]).all()
    assert (yl.numpy()[qi[1::2]]!=gl.numpy()[gi[1::2]]).all()
    x=vals[:4*len(a)].reshape(-1,4,len(KEYS))
    z=vals[4*len(a):].reshape(-1,2,len(KEYS))
    iy=a[:,0].astype(int)
    y=yl.numpy()[iy]
    result={}
    for name,m in [('all',a[:,1]>=0),('moderate',a[:,1]==0),('large',a[:,1]==1)]:
        result[name]=summary(x[m],y[m])
        result[name]['median_ratios']=np.exp(np.median(a[m,-2:],axis=0)).tolist()
        result[name]['median_upper_rank']=(1+np.median(a[m][:,[7,8]],axis=0)).tolist()
        print(j,name,'balanced',{k:round(r['balanced'][0],3) for k,r in result[name]['scores'].items()},flush=True)
    blank={k:interval(50+50*np.sign(z[:,0,i]-z[:,1,i]),yl.numpy()[b[:,0]]) for i,k in enumerate(KEYS)}
    save('diptych',j,dict(diagnostic_only=True,groups=result,blank=blank,inputs=sha,check=checks,
        coverage=prev['coverage'],parent=prev['metrics'],prompts=SENTENCES,checkpoint=C['checkpoint'],
        seconds=time.monotonic()-start,device=t.cuda.get_device_name(),workers=8,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    with t.inference_mode():
        d=text_direction()
        v=load()
        for j in '12':
            while True:
                log=Path('panel_pairs.log').read_text()
                if 'panel_pairs_'+j+'.json' in log:break
                if 'Traceback' in log or 'DONE' in log:raise RuntimeError(log[-300:])
                time.sleep(4)
            run(j,v,d)
    print('DONE')

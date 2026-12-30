from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from torch.nn import functional as F
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for b in blocks[:11]:seq=b(seq)
    u=seq
    b=blocks[11]
    norm=b.ln_1(u)
    first=u+b.attention(norm)
    native=first+b.mlp(b.ln_2(first))
    def read(x):
        return F.normalize(v.ln_post(x)@v.proj,dim=-1)
    def final(x):
        return read(x+b.mlp(b.ln_2(x)))
    x=u[1:].transpose(0,1)
    z=norm[1:].transpose(0,1)
    att=b.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    bq,_,bv=att.in_proj_bias.chunk(3)
    W=att.out_proj.weight
    n=len(z)
    init=v.ln_pre(v.class_embedding+v.positional_embedding[0])
    q0=F.linear(b.ln_1(init),wq,bq).reshape(12,64)
    bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
    def route(x):
        return F.linear(x,bank).transpose(1,2)
    def values(x):
        return F.linear(x,wv).reshape(n,49,12,64).transpose(1,2)
    def pool(logit,table):
        return (logit.softmax(-1).unsqueeze(-2)@table).squeeze(-2).flatten(-2)
    def ar(x):
        return final(u[0]+F.linear(x+bv,W,att.out_proj.bias))
    q=F.linear(norm[0],wq,bq).reshape(n,12,64)
    key=F.linear(z,wk).reshape(n,49,12,64).transpose(1,2)
    natural=(q.unsqueeze(-2)@key.transpose(-1,-2)).squeeze(-2)/8
    base=route(z)
    table=values(z)

    c=F.linear(norm[0],wv).reshape(n,12,64)
    selfkey=F.linear(norm[0],wk).reshape(n,12,64)
    g=t.sigmoid((q*selfkey).sum(-1)/8-t.logsumexp(natural,-1)).unsqueeze(-1)
    m=pool(natural,table).reshape_as(c)
    low=(1-g)*m
    native=read(native[0]);check=ar((low+g*c).flatten(1))
    regular=pool(base,table)
    sketch=ar(m.flatten(1))
    fixed=ar(regular)
    # The first PC is calculated independently for each image via its 49 x 49 Gram matrix.
    local=z.double()-z.double().mean(1,keepdim=True)
    eig,vec=t.linalg.eigh((local@local.transpose(1,2)).cpu())
    order=vec[:,:,-1].argsort(dim=1,stable=True).cuda()[:,None,:].expand(-1,12,-1)
    mass=base.softmax(-1).double()
    ranked=mass.gather(2,order)
    half=ranked.cumsum(2).clamp_max(.5)
    lower=2*t.zeros_like(mass).scatter(2,order,t.diff(half,dim=2,prepend=t.zeros_like(half[:,:,:1])))
    upper=2*mass-lower
    perturb=((mass-lower).float().unsqueeze(-2)@table).squeeze(-2)
    reversed_heads=perturb.clone()
    reversed_heads[:,::2]*=-1
    def states(d):
        return t.stack([ar(regular+d.flatten(1)),ar(regular-d.flatten(1))],1)
    def err(a):return a.abs().flatten(1).amax(1)
    stats=t.stack([err(lower.sum(-1)-1),err(upper.sum(-1)-1),err((lower+upper)*.5-mass),err(perturb.norm(dim=-1)-reversed_heads.norm(dim=-1)),err(native-check),((eig[:,-1]-eig[:,-2])/eig[:,-1].clamp_min(1.e-12)).cuda(),perturb.flatten(1).norm(dim=1)],1)
    return t.cat([native,fixed,states(perturb).flatten(1),states(reversed_heads).flatten(1),stats.float()],1)
D=6*512+7
@t.inference_mode()
def worker():
 from pathlib import Path
 import numpy as np, torch as t, sys, hashlib,json,time
 from torch.nn.functional import normalize
 from experiments.one_sketch.visual import Transformer,LayerNorm
 from experiments.one_sketch.worker import CHECKPOINT_SHA,restrict
 from tf_sbir import metrics
 t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
 k=int(sys.argv[1]);root=Path(__file__).resolve().parent;N=int(sys.argv[3])


 ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 assert hashfile(ck)==CHECKPOINT_SHA;w=t.jit.load(str(ck),map_location='cpu').state_dict()
 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 del w
 def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
 def send(x):
  z=read(x);assert z.size(1)==D;sys.stdout.buffer.write(z.cpu().numpy().tobytes());sys.stdout.buffer.flush()
 read(t.ones(8,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=restrict())),flush=True)
 for i in range(0,N,8):send(receive(8*PIXELS))
 while sys.stdin.buffer.read(1):send(receive(PIXELS))
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N and len(paths)==meta['nq'];h=hashlib.sha256()
 labs=t.tensor([C.index(x.parent.name)for x in photos]);y=np.array([C.index(x.parent.name)for x in paths]);assert np.array_equal(labs.numpy(),np.load('labels.npz')['p'])
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  idx=meta['idx'];a=np.empty((N,D),np.float32);i=0
  for x in data.threaded_batches(Photos(photos),8,3,False):
   raw=x.numpy().tobytes();h.update(raw);w.stdin.write(raw if len(x)==8 else raw*2);w.stdin.flush();a[i:i+len(x)]=np.frombuffer(w.stdout.read(8*D*4),'<f4').reshape(8,D)[:len(x)];i+=len(x)
   if i%800==0:print(i,flush=True)
  assert h.hexdigest()==meta['gallery'] and i==N;print('gallery OK')
  w.stdin.close();assert w.wait(timeout=45)==0
 assert np.isfinite(a).all()
 old=np.load('p871.npz');assert np.array_equal(old['idx'],idx) and old['gallery']==h.hexdigest()
 ref=np.memmap('features871.bin',mode='r',dtype='<f4').reshape(N+len(idx),-1)
 assert hashlib.sha256(ref).hexdigest()==str(old['sha'])
 diff=[np.max(abs(a[:,j*512:(j+1)*512]-ref[:N,u*512:(u+1)*512])) for j,u in enumerate((0,5))];stats=a[:,3072:];print('checks',diff,stats.max(0))
 assert max(diff)<1e-5 and abs(stats[:,:5]).max()<1.e-5
 a.tofile('f902.bin');np.savez_compressed('p902.npz',stats=np.percentile(stats,[0,25,50,75,100],axis=0),drift=diff,guard=str(info['guard']),sha=hashlib.sha256(a).hexdigest(),old=str(old['sha']),gallery=h.hexdigest(),code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()

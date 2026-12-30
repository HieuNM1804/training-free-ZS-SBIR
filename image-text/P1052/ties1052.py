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
    for b in blocks[:10]:seq=b(seq)
    u10=blocks[10].ln_1(seq)[1:].transpose(0,1)
    seq=blocks[10](seq)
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
    def message(x):
        return F.normalize((center(F.linear(x,W))*v.ln_post.weight)@v.proj,dim=-1)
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
    f50=ar(pool(route(norm.transpose(0,1)),F.linear(norm.transpose(0,1),wv).reshape(n,50,12,64).transpose(1,2)))
    v=t.stack([native,ar(low.flatten(1)),ar((m+g*c).flatten(1)),ar(m.flatten(1)),f50,ar(pool(base,table))],1)
    return v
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
 def read(x,photo):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,photo)
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);assert T.shape==(32875,512)
 def post(v):return (90*(v@T.T)).softmax(-1)
 G=[z.T@z for z in (T,T-T.mean(0))];perm=t.randperm(len(T),generator=t.Generator().manual_seed(42)).cuda()
 def build(photos):
  banks=[]
  for j in (0,3,4,5):
   p=t.empty((len(photos),len(T)),device='cuda')
   for i in range(0,len(photos),32):p[i:i+32]=post(photos[i:i+32,j])
   banks.append(p)
  P=photos[:,5];den=[((P@g)*P).sum(1).sqrt()for g in G]
  return photos,banks,den,banks[3].norm(dim=1),banks[3].argmax(1)
 def score(x,index):
  if x.shape!=(1,224,224,3) or x.dtype!=t.uint8:raise ValueError('one RGB')
  photos,banks,den,norm,top=index;v=read(x,False)[0];w=post(v);a=v[3];q=w[3]
  direct=t.stack([v@photos[:,j].T for j in (0,3,4,5)],dim=1)
  sem=t.stack([w@p.T for p in banks],dim=1)
  linear=[((a@g)@photos[:,5].T)/(((a@g)*a).sum().sqrt()*r) for g,r in zip(G,den)]
  controls=t.stack([*linear,sem[3,3]/(q.norm()*norm),q[perm]@banks[3].T,(q.argmax()==top).float()])
  return t.cat([direct[[0,3,4,5]].flatten(0,1),sem[[0,3,4,5]].flatten(0,1),controls]).cpu().numpy()
 warm=t.ones(8,224,224,3,dtype=t.uint8);index=build(read(warm,True));score(warm[:1],index);guard=restrict()
 try:score(warm[:2],index);raise AssertionError()
 except ValueError:pass
 del index,warm
 print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=guard,two='denied')),flush=True)
 photos=t.empty(N,6,512,device='cuda')
 for i in range(0,N,8):photos[i:i+8]=read(receive(8*PIXELS),True)[:min(8,N-i)]
 index=build(photos);print('ready',flush=True)
 while sys.stdin.buffer.read(1):
  sys.stdout.buffer.write(score(receive(PIXELS),index).tobytes());sys.stdout.buffer.flush()
@t.inference_mode()
def evaluate():
 global cut
 start=time.time();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N and len(paths)==meta['nq'];h=hashlib.sha256()
 labs=t.tensor([C.index(x.parent.name)for x in photos]);y=np.array([C.index(x.parent.name)for x in paths]);assert np.array_equal(labs.numpy(),np.load('labels.npz')['p'])
 def begin(idx):
  w=sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(len(idx))],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)
  info=json.loads(w.stdout.readline());assert info['sha']==meta['model'] and info['two']=='denied'
  g=hashlib.sha256()
  for x in data.threaded_batches(Photos([photos[j]for j in idx]),8,3,False):
   raw=x.numpy().tobytes();g.update(raw);w.stdin.write(raw+raw[:PIXELS]*(8-len(x)));w.stdin.flush()
  assert w.stdout.readline().strip()==b'ready';return w,info,g.hexdigest()
 def get(w,q,n):
  w.stdin.write(b'1'+pixels(paths[q]).tobytes());w.stdin.flush();return t.from_numpy(np.frombuffer(w.stdout.read(37*n*4),'<f4').copy().reshape(37,n))
 def close(w):w.stdin.close();assert w.wait(timeout=60)==0
 assert hashlib.sha256(chr(10).join(x.relative_to(INPUT).as_posix() for x in photos).encode()).hexdigest()==meta['psha']
 w,info,digest=begin(np.arange(N));assert digest==meta['gallery']
 ix=np.array(meta['idx']);assert (np.bincount(y[ix])==40).all()
 A=[];ties=[]
 for j,idq in enumerate(ix):
  u=get(w,idq,N)[[23,34]];assert u.isfinite().all()
  ties.append([int(N-(.5*(x+1)).unique().numel())for x in u])
  def diagnostic(x):
   hit=labs[x.topk(200 if k else N,dim=-1).indices].eq(int(y[idq]))
   r=t.arange(1,hit.shape[1]+1,dtype=t.float64)
   return ((hit.cumsum(1)/r*hit).sum(1)/hit.sum(1).clamp_min(1)).numpy()
  A.append(np.stack([diagnostic(x)for x in (((1+u)/2).clamp(t.finfo(u.dtype).eps,1),u)]))
  if j%200==0:print('q',j,flush=True)
 close(w);np.savez_compressed('ties1052.npz',ap=A,ties=ties,y=y[ix],idx=ix,sha=digest,code=sha(__file__),guard=json.dumps(info));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()

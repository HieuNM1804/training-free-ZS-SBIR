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
    stats=t.cat([g[...,0],m.norm(dim=-1),c.norm(dim=-1),F.cosine_similarity(m,c,dim=-1),(native-check).abs().amax(-1,keepdim=True)],-1)
    return t.cat([v.flatten(1),stats,u[0],m.flatten(1),c.flatten(1)],1)
D=6*512+49+3*768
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
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);H=t.zeros(N,len(T),device='cuda')
 def post(x):return (90*(x@T.T)).softmax(-1)
 read(t.ones(8,224,224,3,dtype=t.uint8))
 def score(x):
  if x.shape!=(1,224,224,3) or x.dtype!=t.uint8:raise ValueError()
  v=read(x)[0,:3072].view(6,512);q=post(v);return t.cat([(q@H.T)[[5,3]].flatten(),v[[5,3]].flatten()]).contiguous().cpu().numpy().tobytes()
 score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=restrict())),flush=True)
 photos=t.empty(N,512,device='cuda')
 for i in range(0,N,8):photos[i:i+8]=read(receive(8*PIXELS))[:min(8,N-i),2560:3072]
 for i in range(0,N,32):H[i:i+32]=post(photos[i:i+32])
 del photos
 for i in range(0,N,32):sys.stdout.buffer.write(H[i:i+32].cpu().numpy().tobytes())
 sys.stdout.buffer.flush()
 while sys.stdin.buffer.read(1):sys.stdout.buffer.write(score(receive(PIXELS)));sys.stdout.buffer.flush()
@t.inference_mode()
def evaluate():
 global cut
 start=time.time();sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N and len(paths)==meta['nq'];h=hashlib.sha256()
 labs=t.tensor([C.index(x.parent.name)for x in photos]);y=np.array([C.index(x.parent.name)for x in paths]);assert np.array_equal(labs.numpy(),np.load('labels.npz')['p'])
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  assert hashlib.sha256(chr(10).join(x.relative_to(INPUT).as_posix() for x in photos).encode()).hexdigest()==meta['psha'];i=0
  for x in data.threaded_batches(Photos(photos),8,3,False):
   raw=x.numpy().tobytes();h.update(raw);w.stdin.write(raw if len(x)==8 else raw*2);w.stdin.flush();i+=len(x)
  assert h.hexdigest()==meta['gallery'] and i==N;print('gallery OK')
  ids=np.array([[10192, 1779, 5712, 13905, 1778, 708, 5004, 17635, 2297, 15026, 9110, 1393, 9450, 20055, 14728, 8529, 7559, 3330, -1, 1148, 10670, 8932, 11045, 22238, -1], [3598, 8657, 5690, 10200, 1026, 14528, 7188, 5419, 11793, 19106, -1, 982, 20055, 25559, -1, -1, 6791, 1148, 11045, 22238, 2492]][k]);assert len(ids)==len(C);out=[];G=t.empty(N,32875,device='cuda');rng=np.random.default_rng(42)
  T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);C0=T.cpu().double().numpy();C0-=C0.mean(0)
  for i in range(0,N,32):G[i:i+32]=t.from_numpy(np.frombuffer(w.stdout.read(min(N-i,32)*32875*4),'<f4').copy().reshape(-1,32875))
  for j,path in enumerate(paths):
   w.stdin.write(b'1'+pixels(path).tobytes());w.stdin.flush();q=np.frombuffer(w.stdout.read((N+512)*8),'<f4').copy();assert len(q)==2*(N+512)
   x,y1=q[2*N:].reshape(2,512).astype(float);d=y1-x;h=y1+x;cid=ids[y[j]];unit=lambda z:z/np.linalg.norm(z);M=unit(h);D=unit(d-(d@M)*M);c=C0[max(0,cid)];u=unit(c-(c@M)*M);a=(d@u)*u if cid>=0 else u*0
   z=rng.normal(size=512);V=unit(u-(u@D)*D);z=unit(z-(z@M)*M-(z@D)*D-(z@V)*V);b=(a@D)*D+np.linalg.norm(a-(a@D)*D)*z
   X=np.stack([x,y1,x+a,y1-a,x+b,y1-b]);Q=(90*(t.tensor(X,dtype=t.float32,device='cuda')@T.T)).softmax(1);S=(Q@G.T).cpu().numpy();err=abs(S[:2]-q[:2*N].reshape(2,N)).max();S[:2]=q[:2*N].reshape(2,N)
   m=Q[:,cid].cpu().numpy().astype(float) if cid>=0 else np.zeros(6);col=G[:,cid].cpu().numpy().astype(float)
   def swap(i,l):return ((S[i].astype(float)-m[i]*col)*(1-m[l])/(1-m[i])+m[l]*col).astype('f4')
   items=[*S]+[swap(i,l)for t0 in range(2,6) for i,l in [(t0,t0%2),(t0%2,t0)]]
   vals=metrics.evaluate_batch([(t.from_numpy(z),int(y[j]))for z in items],labs,200 if k else 0,200 if k else 100)[:,0].tolist()
   ex=abs((X[2:4]-X[[1,0]])@c).max()*90 if cid>=0 else 0.
   geom=[ex,abs(np.linalg.norm(X,axis=1)-1).max(),abs(np.linalg.norm(a)-np.linalg.norm(b)),abs(a@d-b@d),err]
   assert max(geom)<1e-5 and np.isfinite(vals).all(),geom
   out.append([*vals,*m,*geom,cid])
   if j%1000==0:print(j,round(time.time()-start,1),max(geom),flush=True)
  w.stdin.close();assert w.wait(timeout=45)==0
 base=np.load('p1028.npz');out=np.array(out);diff=abs(out[:,:2]-base['out'][:,[0,3]]);assert diff.max()<1e-5 and np.array_equal(y,base['y']) and np.array_equal(out[:,-1],base['out'][:,-1])
 np.savez_compressed('p1031.npz',code=sha(__file__),ref=sha('p1028.npz'),idx=np.arange(len(paths)),y=y,out=out,err=diff,guard=str(info['guard']),elapsed=time.time()-start);print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()

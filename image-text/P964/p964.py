from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from torch.nn import functional as F
from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    early=F.normalize(seq,dim=-1)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for b in blocks[:6]:seq=b(seq)
    mid=F.normalize(blocks[6].ln_1(seq)[1:].transpose(0,1),dim=-1)
    for b in blocks[6:11]:seq=b(seq)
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
    vectors=t.stack([native,ar(low.flatten(1)),ar((m+g*c).flatten(1)),ar(m.flatten(1)),f50,ar(pool(base,table))],1)
    def center(x):return x-x.mean(-1,True)
    def unit(x):return F.normalize(x,dim=-1)
    def dot(x,y):return (x*y).sum(-1,True)
    def perp(x,z):return x-dot(z,x)*z
    raw=u[0]; C=center(raw);ln=b.ln_2;f=b.mlp
    order=t.randperm(768,generator=t.Generator().manual_seed(42)).to(raw.device) if perm is None else perm
    def probe(pooling):
        patch=F.linear(pooling+bv,W,att.out_proj.bias);M=center(patch);X=raw+patch;Y=center(X);U=unit(Y)
        inv=(Y.square().mean(-1,True)+ln.eps).rsqrt()
        def F0(r):return f((r*inv)*ln.weight+ln.bias)
        bias=f(ln.bias.expand_as(C));full=f(ln(X));base=X+full
        def replace(c,h):return X+F0(c)+F0(h)-bias
        proposed=replace(C,M);parallel=dot(C,U)*U;part=C-parallel
        fake=parallel+part.norm(dim=-1,keepdim=True)*unit(perp(part[:,order],U))
        sham=replace(fake,Y-fake);A=unit(center(base));B=unit(center(proposed));ca=dot(A,B)
        ctrl=ca*A+perp(B,A).norm(dim=-1,keepdim=True)*unit(perp(center(sham),A))
        matched=base.mean(-1,True)+center(base).norm(dim=-1,keepdim=True)*ctrl
        alt=X+f(ln(raw))+f(ln(patch))-bias
        err=t.cat([(full-F0(Y)).abs().amax(-1,True),(dot(A,unit(center(matched)))-ca).abs(),(fake.norm(dim=-1,keepdim=True)/C.norm(dim=-1,keepdim=True)-1).abs(),((Y-fake).norm(dim=-1,keepdim=True)/M.norm(dim=-1,keepdim=True)-1).abs(),ca],1)
        return t.cat([read(proposed),read(sham),read(matched),read(alt),err],1)
    return t.cat([vectors.flatten(1),probe(m.flatten(1)),probe(pool(base,table))],1)
D=3072+2*(2048+5)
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
 read(t.ones(8,224,224,3,dtype=t.uint8));read(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=restrict())),flush=True)
 for i in range(0,N,8):send(receive(8*PIXELS))
 while sys.stdin.buffer.read(1):send(receive(PIXELS))
@t.inference_mode()
def evaluate():
 start=time.time()
 from experiments.one_sketch.evaluate import INPUT,data,pixels,Photos
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N and len(paths)==meta['nq'];h=hashlib.sha256()
 labs=t.tensor([C.index(x.parent.name)for x in photos]);y=np.array([C.index(x.parent.name)for x in paths]);assert np.array_equal(labs.numpy(),np.load('labels.npz')['p'])
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  info=json.loads(w.stdout.readline());print(info,flush=True);assert info['sha']==meta['model']
  idx=meta['idx'];a=np.memmap("read964.bin",mode="w+",shape=(N+len(idx),D),dtype="<f4");i=0
  for x in data.threaded_batches(Photos(photos),8,3,False):
   raw=x.numpy().tobytes();h.update(raw);w.stdin.write(raw if len(x)==8 else raw*2);w.stdin.flush();a[i:i+len(x)]=np.frombuffer(w.stdout.read(8*D*4),'<f4').reshape(8,D)[:len(x)];i+=len(x)
  assert h.hexdigest()==meta['gallery'] and i==N;print('gallery OK')
  for j,t0 in enumerate(idx):
   w.stdin.write(b'1'+pixels(paths[t0]).tobytes());w.stdin.flush();a[N+j]=np.frombuffer(w.stdout.read(D*4),'<f4')
  w.stdin.close();assert w.wait(timeout=45)==0
 a.flush();f=np.memmap('features871.bin',mode='r',dtype='<f4').reshape(len(a),-1);err=np.array([abs(x[:,:3072]-f[i:i+len(x),:3072]).max() for i in range(0,len(a),64)for x in [a[i:i+64]]]);assert err.max()<1e-5
 def sha(name):
  hh=hashlib.sha256()
  with open(name,'rb')as f:
   for x in iter(lambda:f.read(2**22),b''):hh.update(x)
  return hh.hexdigest()
 np.savez_compressed('p964.npz',elapsed=time.time()-start,sha=sha('read964.bin'),ref=sha('features871.bin'),code=sha(__file__),idx=idx,y=y[idx],err=err,gallery=h.hexdigest(),guard=str(info['guard']));print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()

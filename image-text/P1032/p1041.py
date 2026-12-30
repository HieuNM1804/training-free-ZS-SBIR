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
    alpha=(base if perm else natural).softmax(-1)
    mu=pool(base if perm else natural,table).reshape(n,12,1,64)
    invisible=(alpha.sqrt().unsqueeze(-1)*(table-mu)).transpose(1,2).reshape(n,49,768)
    err=((alpha.unsqueeze(-1)*mu).sum(2)-mu.squeeze(2)).abs().flatten(1).amax(1)
    def residual(x):return x-x.mean(1,keepdim=True)
    meta=t.cat((mu.flatten(1),table.mean(2).flatten(1),alpha.flatten(1),v[:,5 if perm else 3]),1)
    return v,err,(meta,invisible)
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
 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda',weights_only=True);H=t.zeros(N,len(T),device='cuda')
 def post(x):return (90*(x@T.T)).softmax(-1)
 def emit(e,r):
  sys.stdout.buffer.write(e.cpu().numpy().tobytes());sys.stdout.buffer.write(r[0].contiguous().cpu().numpy().tobytes()+r[1].half().contiguous().cpu().numpy().tobytes())
 def score(x):
  if x.shape!=(1,224,224,3) or x.dtype!=t.uint8:raise ValueError('only one query')
  v,e,r=read(x,False);return (post(v[0])@H.T)[3].contiguous(),e,r
 read(t.ones(8,224,224,3,dtype=t.uint8),True);score(t.ones(1,224,224,3,dtype=t.uint8));guard=restrict()
 try:score(t.zeros(2,224,224,3,dtype=t.uint8));raise AssertionError()
 except ValueError:pass
 try:open(__file__);raise AssertionError()
 except PermissionError:pass
 print(json.dumps(dict(sha=CHECKPOINT_SHA,guard=guard,two='denied',files='denied')),flush=True)
 photos=t.empty(N,512,device='cuda')
 for i in range(0,N,8):
  l=min(N-i,8);v,e,r=read(receive(8*PIXELS),True);photos[i:i+l]=v[:l,5];emit(e[:l],(r[0][:l],r[1][:l]));sys.stdout.buffer.flush()
 for i in range(0,N,32):H[i:i+32]=post(photos[i:i+32])
 del photos
 while sys.stdin.buffer.read(1):
  s,e,r=score(receive(PIXELS));sys.stdout.buffer.write(s.cpu().numpy().tobytes());emit(e,r);sys.stdout.buffer.flush()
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
  idx=np.setdiff1d(np.arange(len(paths)),meta['idx']);E=[];A=[];S=np.lib.format.open_memmap('scores1041.npy',mode='w+',dtype='<f4',shape=(len(idx),N))
  def features(l):
   E.extend(np.frombuffer(w.stdout.read(l*4),'<f4'));buf=w.stdout.read(l*(2636*4+49*768*2));assert len(buf)==l*(2636*4+49*768*2);f.write(buf[:l*2636*4]);ff.write(buf[l*2636*4:])
  with open('mu1041.bin','xb')as f,open('R1041.bin','xb')as ff:
   for x in data.threaded_batches(Photos(photos),8,3,False):
    raw=x.numpy().tobytes();h.update(raw);w.stdin.write(raw+raw[:PIXELS]*(8-len(x)));w.stdin.flush();features(len(x));i+=len(x)
   assert h.hexdigest()==meta['gallery'] and i==N;print('gallery OK',time.time()-start,max(E))
   for j in idx:
    w.stdin.write(b'1'+pixels(paths[j]).tobytes());w.stdin.flush();s=np.frombuffer(w.stdout.read(N*4),'<f4').copy();features(1)
    assert len(s)==N and s.min()>0 and np.isfinite(s).all()
    kd=metrics.evaluate_batch([(t.from_numpy(s),int(y[j]))],labs,200 if k else 0,200 if k else 100)
    S[len(A)]=s;A.append(kd[0].numpy())
    if len(A)%500==0:print(len(A),time.time()-start,max(E))
  w.stdin.close();assert w.wait(timeout=45)==0
 assert max(E)<1e-4 and np.array_equal(y[meta['idx']],np.load('labels.npz')['q'])
 S.flush()
 with open('R1041.bin','rb')as f:patchhash=hashlib.file_digest(f,'sha256').hexdigest()
 np.savez_compressed('p1041.npz',idx=idx,y=y[idx],ap=A,err=E,code=sha(__file__),gallery=h.hexdigest(),patchhash=patchhash,mu=sha('mu1041.bin'),scores=sha('scores1041.npy'),guard=json.dumps(info),elapsed=time.time()-start);print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()

I=[15026,14728,2492]
arr=[[49406, 320, 3610, 539, 320, 23565, 269, 518, 3329, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 753, 46519, 4902, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 791, 1538, 21138, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23565, 269, 518, 23565, 533, 320, 3329, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 3329, 791, 320, 25789, 36498, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 753, 46519, 4902, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 791, 1538, 21138, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23565, 269, 518, 23565, 533, 320, 3329, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 6880, 1070, 9568, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 791, 1237, 2408, 612, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 23132, 269, 518, 23132, 533, 320, 4246, 664, 2058, 269, 49407, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 791, 320, 19873, 6648, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 6880, 1070, 9568, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 791, 1237, 2408, 612, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 23132, 269, 518, 23132, 533, 320, 4246, 664, 2058, 269, 49407, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 3243, 530, 1395, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 791, 3313, 1072, 542, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 3610, 539, 320, 4879, 269, 518, 4879, 533, 550, 2516, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 791, 320, 3999, 6481, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 3243, 530, 1395, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 791, 3313, 1072, 542, 269, 49407, 0, 0, 0, 0, 0, 0, 0], [49406, 320, 1125, 539, 518, 4879, 269, 518, 4879, 533, 550, 2516, 269, 49407, 0, 0, 0, 0, 0, 0, 0, 0]]
from pathlib import Path
import sys, numpy as np,torch as t,hashlib,json,subprocess as sp,time
from experiments.one_sketch.worker import receive,PIXELS,VisionTransformer,CLIP_MEAN,CLIP_STD
from torch.nn import functional as F
from experiments.one_sketch.paths import center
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
    w=base.softmax(-1)
    route=ar(pool(base,table))
    native=ar(pool(natural,table))
    return t.stack([route,native,ar(table.mean(2).flatten(-2)),final(u[0]),ar(pool(natural,table.roll(1,2)))],1)

from tf_sbir import metrics
root=Path(__file__).resolve().parent;k=int(sys.argv[1]);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.backends.cudnn.allow_tf32=False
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
 n=len(arr[0]);mask=t.full((n,n),float('-inf')).triu_(1)
 enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
 ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
 tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
 def embed(x):
  e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)


 V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({key[7:]:x for key,x in w.items()if key.startswith('visual.')});V=V.float().eval().cuda().requires_grad_(False)
 mean,std=[t.tensor(x,device='cuda')[:,None,None] for x in (CLIP_MEAN,CLIP_STD)]
 X=embed(t.tensor(arr,device='cuda')).view(3,2,4,512)





 T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512);wid=I[2*k];u=X[2*k,0,2*k];m=2;del w,ln,enc,tok,pos,proj
 def read(x):return encode(V,(x.cuda().permute(0,3,1,2).contiguous().float()/255-mean)/std,None)
 G=t.empty(N,len(T),device='cuda')
 def score(x):
  feat=read(x)[0];q=feat[1];a=90*(q.repeat(4,1)@T.T);a[3,wid]=90*(q@u);r=a.softmax(1);d=90*(feat[2:]@(u-T[wid]));return t.cat([t.cat([r@G.T,r[:,wid:wid+1]],1)[2:].flatten(),d]).cpu().numpy().tobytes()
 read(t.ones(8,224,224,3,dtype=t.uint8));G.zero_();score(t.ones(1,224,224,3,dtype=t.uint8));print(json.dumps(dict(m=m,sha=CHECKPOINT_SHA,guard=restrict())),flush=True);out=sys.stdout.buffer
 for i in range(0,N,8):
  h=(90*(read(receive(8*PIXELS))[:,0].contiguous()@T.T)).softmax(1);G[i:i+8]=h[:min(8,N-i)]
 out.write(G[:,wid].contiguous().cpu().numpy().tobytes());out.flush()
 while sys.stdin.buffer.read(1):
  out.write(score(receive(PIXELS)));out.flush()
@t.inference_mode()
def evaluate():
 from experiments.one_sketch.evaluate import INPUT,data,pixels
 meta=json.loads((root/'expected.json').read_text())[k];N=meta['n'];C=sorted(data.UNSEEN_CLASSES['sketchy_'+str(k+1)]);paths=sorted(map(Path,data.collect_paths(INPUT,C,'sketch')[0]));assert hashlib.sha256('\n'.join(x.relative_to(INPUT).as_posix()for x in paths).encode()).hexdigest()==meta['qsha']
 cache=json.loads(Path('cache.json').read_text());assert hashlib.sha256(Path('p.bin').read_bytes()).hexdigest()==cache['p'][0];P=np.memmap('p.bin',mode='r',dtype='<f4').reshape(-1,4,512)[:N,0]
 L=np.load('labels.npz');labs=t.from_numpy(L['p']);assert len(labs)==N;
 def src(i):return paths[i].parent.name,paths[i].stem.rsplit('-',1)[0]

 names=[('parrot','chicken'),('window','door')][k];idx=[i for i,p in enumerate(paths) if p.parent.name in names];u={v:j for j,v in enumerate(sorted(set(map(src,idx))))};grp=np.array([u[src(i)] for i in idx]);y=np.array([C.index(paths[i].parent.name) for i in idx]);cut=200 if k else N
 with sp.Popen([sys.executable,'-Bu',str(Path(__file__).resolve()),str(k),'rgb',str(N)],stdin=sp.PIPE,stdout=sp.PIPE,cwd=root)as w:
  from experiments.one_sketch.evaluate import Photos
  photos=sorted(map(Path,data.collect_paths(INPUT,C,'photo')[0]));assert len(photos)==N;h=hashlib.sha256();info=json.loads(w.stdout.readline());print(info,flush=True)
  for x in data.threaded_batches(Photos(photos),8,3,False):
   a=x.numpy().tobytes();h.update(a);w.stdin.write(a if len(x)==8 else a*2)
  w.stdin.flush();assert h.hexdigest()==meta['gallery'];print(info,flush=True);assert info['sha']==cache['sha'];M=2;g=np.frombuffer(w.stdout.read(N*4),'<f4').astype(float);ss=[];p=[];extras=[];tic=time.time()
  for j,i in enumerate(idx):
   w.stdin.write(b'Q'+pixels(paths[i]).tobytes());w.stdin.flush();raw=np.frombuffer(w.stdout.read((M*(N+1)+3)*4),'<f4');extras.append(raw[-3:]);r=raw[:-3].reshape(M,N+1);ss.append(r[:,:N]);p.append(r[:,N])
   if j%250==0:print(j,round(time.time()-tic,2),flush=True)
  w.stdin.close();assert w.wait()==0
 p=np.stack(p).astype(float);d=np.diff(np.log(p)-np.log1p(-p),axis=1).ravel();b=np.zeros_like(d)
 for side in (0,1):
  b[grp%2==side]=np.mean([d[(grp%2!=side)&(y==c)].mean()for c in np.unique(y)])
 aps=[];err=[]
 for j,r in enumerate(ss):
  def at(x):
   t0=np.exp(x)-1;v=p[j,0]*t0;return (r[0].astype(float)+v*g)/(1+v)
  err.append(abs(at(d[j])-r[1]).max());rows=[*r,at(b[j]),at(d[j]-b[j]),at(d[j]),*[at(d[j]-e) for e in extras[j]]];s=t.tensor(np.stack(rows),dtype=t.float32);aps.append(metrics.evaluate_batch([(row,int(y[j])) for row in s],labs,200 if k else 0,200)[:,0].numpy())
 np.savez_compressed('p863.npz',extra=extras,grp=grp,idx=idx,y=y,b=b,d=d,ap=aps,err=err,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')
if __name__=='__main__':
 if len(sys.argv)>2:worker()
 else:evaluate()

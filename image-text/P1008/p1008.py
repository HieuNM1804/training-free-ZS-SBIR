import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
import time
start=time.time()
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
idx=meta['idx']
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
cap=np.load('p871.npz');assert sha('features871.bin')==str(cap['sha'])
V=np.memmap('features871.bin',mode='c',dtype='<f4').reshape(N+len(idx),-1)[:,:3072];Q=V[N:];photos=t.from_numpy(V[:N,2560:].copy()).cuda()
import torch.nn.functional as F
from experiments.one_sketch.paths import IDBITS,IDSHA
from experiments.one_sketch.worker import CHECKPOINT_SHA
def banks(w):
    from experiments.one_sketch.visual import Transformer,LayerNorm
    import numpy as np,base64,hashlib
    ids=np.flatnonzero(np.unpackbits(np.frombuffer(base64.b64decode(IDBITS),np.uint8))).astype('<i4')
    assert len(ids)==32875 and hashlib.sha256(ids.tobytes()).hexdigest()==IDSHA
    mask=t.full((77,77),float('-inf')).triu_(1)
    enc=Transformer(512,12,8,mask)
    enc.load_state_dict({k[12:]:x for k,x in w.items() if k.startswith('transformer.')})
    ln=LayerNorm(512);ln.load_state_dict({k[9:]:x for k,x in w.items() if k.startswith('ln_final.')})
    enc=enc.cuda().eval().requires_grad_(False);ln=ln.cuda().eval().requires_grad_(False)
    tok,pos,proj=[w[k].float().cuda() for k in ('token_embedding.weight','positional_embedding','text_projection')]
    def run(x):
        n=x.shape[1]
        for b in enc.resblocks:b.attn_mask=mask[:n,:n].to(x.device)
        z=(tok[x]+pos[:n]).transpose(0,1);out=[]
        for block in enc.resblocks:
            z=block(z);out.append(F.normalize(ln(z.transpose(0,1))[:,7]@proj,dim=-1))
        return t.stack(out)
    return t.cat([run(t.tensor([[49406,320,3610,539,320,int(i),269,49407]for i in c],device='cuda'))for c in np.array_split(ids,257)],1)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert sha(ck)==CHECKPOINT_SHA
D=banks(t.jit.load(str(ck),map_location='cpu').state_dict());print('replay',float((D[-1]-T).abs().max()));assert t.equal(D[-1],T)

prepared=time.time()-start;H=t.empty(N,len(T),device='cuda');ap=[];words=[];stats=[];cost=[];checks=[]
for j,(sk,ph) in enumerate([(10,10),(10,11),(11,10),(11,11)]):
 t0=time.time()
 def vec(x,o,m=11):
  u=90*(x@D[o].T);p=u.softmax(-1)
  if o==m:return p
  v=(90*(x@D[m].T)).softmax(-1);d=v.sort(dim=1,descending=True).values;idxs=u.argsort(dim=1,descending=True,stable=True)
  return t.empty_like(v).scatter_(1,idxs,d)
 for i in range(0,N,32):H[i:i+32]=vec(photos[i:i+32],ph)
 def query(x):
  v=vec(t.from_numpy(x).view(6,512).cuda(),sk);return (v@H.T)[3].cpu(),v[3].argmax()
 S,I=zip(*(query(x)for x in Q));S=t.stack(S);assert S.isfinite().all();words.append(t.stack(I).cpu().numpy());assert t.max(t.abs(H.sum(1)-1))<1e-5
 L=np.load('labels.npz');y=L['q'];lab=t.from_numpy(L['p']);vals=[]
 for i,z in enumerate(S):
  ids=((z+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;h=(lab[ids]==int(y[i])).float();val=(h*h.cumsum(0)/t.arange(1,cut+1)).sum()/h.sum().clamp_min(1);vals.append(float(val))
  if i in [0,len(S)-1]:
   kd=metrics.evaluate_batch([(z,int(y[i]))],lab,200 if k else 0,200 if k else 100);checks.append(abs(float(kd[0,0])-float(val)))
 ap.append(vals);cost.append(time.time()-t0);print(j+1,round(cost[-1],2),flush=True)
assert abs(np.array(ap)[[0,3]]-np.load('p1007.npz')['ap'][[1,3]]).max()<1e-5
base=np.load('p961.npz');err=abs(np.array(ap[-1])-base['ap'][:,0]);assert np.array_equal(idx,base['idx'])and np.array_equal(y,base['y'])and err.max()<1e-5 and max(checks)<2e-5
np.savez_compressed('p1008.npz',code=sha(__file__),ref=sha('p1007.npz'),idx=idx,y=y,ap=ap,words=np.array(words,'uint16'),stats=stats,err=err,checks=checks,elapsed=time.time()-start,prepare=prepared,cost=cost,peak=t.cuda.max_memory_allocated());print('done')

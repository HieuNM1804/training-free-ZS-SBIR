from pathlib import Path
import numpy as np, torch as t, sys, hashlib,json,time
from torch.nn.functional import normalize
from experiments.one_sketch.visual import Transformer,LayerNorm
from b1_717 import rebuild,query
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
D=np.load(root/'ids717.npz');tokens=t.from_numpy(D['ids'].astype('i8')).cuda();assert tokens.shape[:2]==(18,601)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert hashfile(ck)==cache['sha']==meta['model'];w=t.jit.load(str(ck),map_location='cpu').state_dict()
n=tokens.shape[-1];mask=t.full((n,n),float('-inf')).triu_(1)
enc=Transformer(512,12,8,mask);enc.load_state_dict({key[12:]:x for key,x in w.items() if key.startswith('transformer.')});enc=enc.cuda().eval().requires_grad_(False)
ln=LayerNorm(512);ln.load_state_dict({key[9:]:x for key,x in w.items() if key.startswith('ln_final.')});ln=ln.cuda().eval().requires_grad_(False)
tok,pos,proj=[w[key].float().cuda()for key in ('token_embedding.weight','positional_embedding','text_projection')]
def embed(x):
 e=enc((tok[x]+pos[:n]).transpose(0,1)).transpose(0,1);return normalize(ln(e)[t.arange(len(x)),x.argmax(-1)]@proj,dim=-1)
B={key:t.cat([embed(x)for x in ids.split(128)]) for key,ids in zip(D['keys'],tokens)}
assert all(v.isfinite().all()for v in B.values())
del w,enc,ln,tok,pos,proj
print('encoded',len(B),hashfile(root/'ids717.npz'),flush=True)
def load(key):
 p=Path(key+'.bin');assert hashfile(p)==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)[:N]).cuda()
P=load('p');Q=load('q');T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
err=float((T@B['0short'][160]).max());assert err>.99999
print('dog dot',err,flush=True)
print('cache',N,len(Q),flush=True)
L=np.load('labels.npz');labs=t.from_numpy(L['p']);y=L['q'];idx=meta['idx'];assert len(labs)==N and len(idx)==len(y)==len(Q)
def evaluate(s,target):
 assert s.isfinite().all() and s.abs().max()<1.0001
 top=((s+1)*.5).clamp(t.finfo(t.float32).eps,1.).topk(cut).indices;hit=(labs[top]==target).float();ap=(hit*hit.cumsum(1)/t.arange(1,cut+1)).sum(1)/hit.sum(1).clamp_min(1)
 return t.stack([ap,hit[:,:200].sum(1)])
photo=(90*(P[:,0]@T.T)).softmax(-1)
pairs=[(str(j)+a,'6'+a)for j in range(6)for a in ('short','specific')]+[('0specific','6short'),('0short','6specific'),('0shuffle','6shuffle'),('0generic','6generic')]
extra=[('0'+x,'0'+z)for x,z in [('short','short'),('specific','specific'),('short','specific'),('specific','short'),('shuffle','shuffle'),('generic','generic')]]
G=[rebuild(B[u],B[v]) for u,v in pairs]
H={v:(90*(P[:,0]@B[v].T)).softmax(-1) for _,v in pairs+extra}
names=['dd','p376','cls']+[f'dot/{a}/{b}'for a,b in pairs+extra]+[f'b1/{a}/{b}'for a,b in pairs]
print('banks ready',len(names),flush=True)
values=[];checks=[]
for i,q in enumerate(Q):
 base=(90*(q[:2]@T.T)).softmax(-1)@photo.T
 z={u:(90*(q[1]@B[u].T)).softmax(0) for u,_ in pairs}
 scores=t.cat([base,(P[:,2]@q[2])[None],t.stack([H[v]@z[u]for u,v in pairs+extra]),t.cat([query(g,q[2:3],601,30.) for g in G])@P[:,2].T]).cpu()
 val=evaluate(scores,int(y[i]));values.append(val.numpy())
 if i in (0,len(y)-1):
  actual=metrics.evaluate_batch([(row,int(y[i]))for row in scores],labs,200 if k else 0,200)
  checks.append(float(abs(actual[:,0]-val[0]).max()));assert max(checks)<.00002 and (actual[:,1]*200-val[1]).abs().max()<.001
 if not i%200:print(i,flush=True)
assert hashfile(ck)==cache['sha']
np.savez_compressed('p717.npz',scores=np.array(values),names=names,y=y,idx=idx,checks=checks,dog=err,N=N,model=cache['sha'],bank=hashfile(root/'ids717.npz'));print('done')

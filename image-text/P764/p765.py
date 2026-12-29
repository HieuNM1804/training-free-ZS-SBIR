import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
from tf_sbir import metrics
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);root=Path(__file__).resolve().parent;cache=json.loads(Path('cache.json').read_text());N=cache['N'];meta=json.loads((root/'expected.json').read_text())[k];assert N==meta['n'];cut=200 if k else N
def load(key):
 p=Path(key+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[key][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
P=load('p');R=load('ref')[:,0].reshape(83,16,2,512);G=P[N:,0].reshape(83,16,512);T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512)
def post(x):return (90*(x@T.T)).softmax(-1)
from experiments.one_sketch.worker import CHECKPOINT_SHA
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==CHECKPOINT_SHA
w=t.jit.load(str(ck),map_location='cpu').state_dict();F=w['text_projection'].cuda().double();gain=w['ln_final.weight'].cuda().double();bias=w['ln_final.bias'].cuda().double();normal=t.linalg.solve(F,gain.reciprocal());normal/=normal.norm()
Z=T.double()-T.double().mean(0);U,S,Vh=t.linalg.svd(Z,full_matrices=False,driver='gesvd');v=S.square()/len(T);g=t.linalg.svd(F).Vh[-1];a=Vh[-1];geom=t.stack([v[-1],v[-2],v[0],(a@g).abs(),(a@normal).abs(),(normal@g).abs(),(bias@F@normal).abs(),(T.double()@normal).std()]);print('geom',geom.tolist(),flush=True)
L=load('ref')[:,1] if not k else P[N:,0];X=L.double()@Vh.T;f=[];m=[]
for e in [1,0,-1]:
 A=X*S.pow(e);z=A[:,-1].square()/A.square().sum(1);f.append([float(z.mean()),float(z.median()),float((z>.5).double().mean())]);best=t.cat([(y@U.T).argmax(1) for y in A.split(64)]);u,c=t.unique(best,return_counts=True);m.append([len(u),int(c.max()),len(best)])
print('fractions',f,'modes',m,flush=True);np.savez_compressed('p765.npz',geom=geom.cpu().numpy(),f=f,m=m,code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest());print('done')

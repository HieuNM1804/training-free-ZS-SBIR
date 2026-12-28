from pathlib import Path
import hashlib,json,sys,numpy as np,torch as t
k=int(sys.argv[1]);base=Path.cwd();n=(14179,12694)[k];m=json.loads(Path('encoded.json').read_text());assert m['nq']==n and m['beta']==90
t.set_num_threads(1);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
T=t.load(base.parents[1]/'residual350a'/f'frozen{k}.pt',map_location='cuda:0',weights_only=True)[0].double();D=T-T.mean(0)
h=np.load('p478.npz');z=np.load('siblings479.npz');a=np.load('eval.npz');assert m['qsha']==str(z['qsha'])==str(h['qsha'])
i=z['idx'].astype(int);j=z['alt'].astype(int);y=a['q'][i];w=a['w'].astype(int);known=w>=0;assert known[y].all() and (a['q'][j.clip(min=0)][j>=0]==np.broadcast_to(y[:,None],j.shape)[j>=0]).all()
B=t.tensor(w.clip(min=0),device='cuda');A=D[B];norm=A.norm(dim=1);E=A/norm[:,None];inv=np.arange(len(w));inv[known]=np.roll(inv[known],1)
new=base.parents[1]/'parts484a'/str(k);meta=json.loads((new/'encoded.json').read_text());assert all(meta[a0]==m[a0] for a0 in ['qsha','model','nq','beta'])
x=t.tensor(np.fromfile(new/'features.bin','<f4').reshape(n,6,512),device='cuda',dtype=t.float64);C=x[:,1:];C=C*(90/C.sum(1).norm(dim=1))[:,None,None];err=(C.sum(1)/90-x[:,0]).abs().max();assert err<1e-5,err
s=np.load('p482.npz');u,l,r=s['u'],s['l'],s['r'];ok=(s['H']<=32)&(s['L']>512);u,l,r=u[ok],l[ok],r[ok];ids=t.tensor(np.unique(u),device='cuda');den=t.tensor(np.bincount(u,minlength=len(i)),device='cuda').clamp_min(1)
# Offline post-hoc decomposition for the retained P482 sketch pairs only.
sub=base.parents[1]/'parts485a'/str(k);info=json.loads((sub/'encoded.json').read_text());assert all(info[f]==m[f] for f in ['qsha','model','beta'])
ix=np.asarray(info['indices']);assert np.array_equal(ix,np.unique(np.r_[j[u,l],j[u,r]]))
raw=t.tensor(np.fromfile(sub/'features.bin','<f4').reshape(len(ix),12,49,65),device='cuda',dtype=t.float64)
ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==m['model']
state=t.jit.load(str(ck),map_location='cpu').state_dict();get=lambda n:state['visual.'+n].cuda().double()
G=get('ln_post.weight')[:,None]*get('proj');L=get('transformer.resblocks.11.attn.out_proj.weight').T@(G-G.mean(0))
N=90/x[:,1:].sum(1).norm(dim=1);U=t.tensor(u,device='cuda');Z=D[h['h'][i[u]].astype(int)];E0=E[y[u]];Z-=((Z*E0[:,None]).sum(2)[:,:,None]*E0[:,None]);assert (Z*E0[:,None]).sum(2).abs().max()<1e-8
assert (raw[:,:,:,0].sum(2)-1).abs().max()<1e-5
# Shapley under a product of four scalar factors, accumulated for each head and alternative word.
def shapley(lo,hi):
 out=[]
 for z0 in range(4):
  f=[v for v in range(4) if v!=z0];v=0
  for mask in range(8):
   c=1/(4,12,12,4)[mask.bit_count()]
   for j0,b0 in enumerate(f):c=c*(hi if (mask>>j0)&1 else lo)[b0]
   v=v+c
  out.append((hi[z0]-lo[z0])*v)
 return t.stack(out,1)
def ln(x,key):return t.nn.functional.layer_norm(x,(768,),get(key+'.weight'),get(key+'.bias'),1e-5)
pfx='transformer.resblocks.11.';q0=ln(ln(get('class_embedding')+get('positional_embedding')[0],'ln_pre'),pfx+'ln_1')
Wq,Wk,Wv=get(pfx+'attn.in_proj_weight').chunk(3);bq=get(pfx+'attn.in_proj_bias')[:768];gamma=get(pfx+'ln_1.weight')
R=t.einsum('hc,hcw->hw',((Wq@q0+bq)/8).view(12,64),Wk.view(12,64,768))*gamma;R-=R.mean(1,keepdim=True)
B=Wv*gamma;B-=B.mean(1,keepdim=True);B=B.T.contiguous()
assert t.linalg.matrix_rank(R)==12 and raw[...,0].min()>0
ell=raw[...,0].log();ell-=ell.mean(2,keepdim=True)
co=t.einsum('hd,dhc->hc',R,B.view(768,12,64))/R.square().sum(1,keepdim=True)
selfv=ell[:,:,:,None]*co[None,:,None,:];span=(ell.transpose(1,2)@(t.linalg.pinv(R.T)@B)).view(-1,49,12,64).transpose(1,2)

result=[];errors=[]
for o in range(0,len(u),96):
 sl=slice(o,o+96);Q=(Z[sl]@L.T).reshape(-1,32,12,64).permute(0,2,3,1)
 def factors(v):
  b=j[u[sl],v[sl]];X=raw[np.searchsorted(ix,b)];a0=X[:,:,:,0]-1/49;V=X[:,:,:,1:]@Q;V=V-V.mean(2,keepdim=True)
  A0=a0.norm(dim=2,keepdim=True);V0=V.norm(dim=2);dot=(a0[:,:,:,None]*V).sum(2);R=dot/(A0*V0).clamp_min(1e-24);nn=N[b,None,None]
  z=np.searchsorted(ix,b);factor=(A0*V0).clamp_min(1e-24)
  def contribution(y):return (a0[:,:,:,None]*(y[z]@Q)).sum(2)/factor
  c1=contribution(selfv);c2=contribution(span)
  return (A0,V0,R,nn),t.stack([c1,c2-c1,R-c2],1)
 lo,d0=factors(r);hi,d1=factors(l);S=shapley(lo,hi)[:,2];out=t.stack([shapley((*lo[:2],d0[:,b],lo[3]),(*hi[:2],d1[:,b],hi[3]))[:,2] for b in range(3)],1)
 errors.append((S-out.sum(1)).abs().max());result.append(out.sum(2))
assert max(errors)<1e-8
M=t.zeros(len(i),3,32,dtype=t.float64,device='cuda');M.index_add_(0,U,t.cat(result));M=(M/den[:,None,None])[ids].cpu().numpy()
ref=np.load('p485.npz');assert np.array_equal(ref['idx'],ids.cpu().numpy());delta=M.sum(1)-ref['terms'][:,2];print('check',abs(delta).max(),flush=True);assert abs(delta).max()<.0001
np.savez_compressed('p486.npz',idx=ref['idx'],terms=M.astype('<f4'),qsha=m['qsha'],err=abs(delta).max(),shapley=max(errors).item());print('done',M.shape)

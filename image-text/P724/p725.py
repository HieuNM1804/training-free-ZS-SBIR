import hashlib,json,numpy as np,torch as t,sys
from torch.nn import functional as F
from pathlib import Path
from experiments.one_sketch.visual import VisionTransformer
t.set_num_threads(1);t.manual_seed(42);t.set_grad_enabled(False);t.backends.cuda.matmul.allow_tf32=False
k=int(sys.argv[1]);I=np.arange(k,83,2);m=json.loads(Path('cache.json').read_text());ck,=Path('/kaggle/input/datasets/nguynminhhiuu/clipvit32').rglob('ViT-B-32.pt');assert hashlib.sha256(ck.read_bytes()).hexdigest()==m['sha']
w=t.jit.load(str(ck),map_location='cpu').state_dict();V=VisionTransformer(224,32,768,12,12,512);V.load_state_dict({n[7:]:x for n,x in w.items() if n.startswith('visual.')});V=V.eval().requires_grad_(False).float().cuda();del w
def load(s):
 p=Path(s+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==m[s][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,2,50,768)).cuda()
L=t.arange(49,device='cuda');u=t.cat([L[L%7<6],L[:42]]);v=t.cat([L[L%7<6]+1,L[:42]+7]);perm=t.randperm(49,device='cuda');checks=[]
root=Path('/kaggle/working/abd630');folder=root/str(k);cache=json.loads((folder/'cache.json').read_text())
def other(n):
 p=folder/(n+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==cache[n][0];return t.from_numpy(np.memmap(p,mode='c',dtype='<f4').reshape(-1,4,512)).cuda()
G=other('p')[cache['N']:,0];O=other('ref').reshape(83,32,4,512)[k::2].flatten(0,1)[:,:3];T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512) and len(G)==1328
D=(90*(G@T.T)).softmax(1);del G
b,c=V.transformer.resblocks[10:];a=c.attn;wq,wk,wv=a.in_proj_weight.chunk(3);bq,_,bv=a.in_proj_bias.chunk(3)
init=V.ln_pre(V.class_embedding+V.positional_embedding[0]);q0=F.linear(c.ln_1(init),wq,bq).view(12,64);bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
def read(x):
 n=len(x);z=c.ln_1(x);y=x+c.attention(z.transpose(0,1)).transpose(0,1);r=z[:,1:];q=F.linear(z[:,0],wq,bq).view(n,12,64);keys=F.linear(r,wk).view(n,49,12,64).transpose(1,2);vs=F.linear(r,wv).view(n,49,12,64).transpose(1,2)
 fixed=F.linear(r,bank).transpose(1,2);natural=((q.unsqueeze(-2)@keys.transpose(-1,-2))/8).squeeze(-2)
 # Each consecutive group of 13 shares the same block 11 CLS.
 key0=F.linear(z[:,0],wk).view(n,12,64);v0=F.linear(z[:,0],wv).view(n,12,64)
 l0=(q*key0).sum(-1)/8
 s=(l0-natural.logsumexp(-1)).sigmoid().unsqueeze(-1)
 R=(natural.softmax(-1).unsqueeze(-2)@vs).squeeze(-2)
 def repeat0(tensor):return tensor[::13].repeat_interleave(13,dim=0)
 def mix(u,v):return t.lerp(u,v0,v).flatten(1)
 tab=t.stack([mix(R,s),mix(R,repeat0(s)),mix(repeat0(R),s)],1)
 h=x[:,None,0]+a.out_proj(tab+bv)
 checks.append(((h[:,0]-y[:,0]).norm(dim=-1)/y[:,0].norm(dim=-1)).max())
 return F.normalize(V.ln_post(h+c.mlp(c.ln_2(h)))@V.proj,dim=-1)
def correction(x,y,i,j):
 old=(x[:,i]-x[:,j]).norm(dim=-1,keepdim=True);d=y[:,i]-y[:,j];new=d.norm(dim=-1,keepdim=True);assert new.min()>0
 dh=.5*(old-new).clamp_min(0)*d/new;h=t.zeros_like(x);h[:,i]=dh;h[:,j]=-dh
 checks.append(((d+2*dh).norm(dim=-1,keepdim=True)/t.maximum(old,new)-1).abs().max());return h
Z=load('ref');replay=[];change=[];aps=[];ctl=[];delta=[]
for offset,xs in enumerate(Z.split(8)):
 x=xs[:,0];y=x+b.attention(b.ln_1(x).transpose(0,1)).transpose(0,1);hs=[t.zeros_like(x)]
 for stride in [1,7]:
  for parity in [0,1]:
   pos=(L//stride)%7;ii=1+L[(pos<6)&(pos%2==parity)];hh=correction(x,y,ii,ii+stride);hs.extend([hh, t.cat([hh[:,:1],hh[:,1+perm]],1),-hh])
 e=t.stack(hs,1);assert not e[:,:,0].any();delta.append(e.norm(dim=(2,3))/y.norm(dim=(1,2))[:,None]);u=(y[:,None]+e).flatten(0,1);u=u+b.mlp(b.ln_2(u));checks.append((u[::13]-xs[:,1]).abs().max()/xs[:,1].abs().max())
 if not offset:
  z=u[::13];r=z+c.attention(c.ln_1(z).transpose(0,1)).transpose(0,1);r2=r+e[:,1];f=lambda a:V.ln_post((a+c.mlp(c.ln_2(a)))[:,0])@V.proj;assert t.equal(f(r),f(r2))
 out=read(u).view(len(x),13,3,512);replay.append((out[:,0]-O[8*offset:8*offset+len(x),2:3]).norm(dim=-1));change.append((out-out[:,:1]).norm(dim=-1))
 scores=(90*(out.flatten(0,2)@T.T)).softmax(-1)@D.T;order=scores.argsort(descending=True).view(len(x),13,3,-1);truth=(order//16==I[offset//4]).float();ap=(truth*truth.cumsum(3)/t.arange(1,1329,device='cuda')).sum(3)/16;aps.append(ap)
 if offset%40==0:print(offset,flush=True)
err=t.cat(replay).max(0).values.cpu().numpy();ch=t.stack(checks).max().item();print('baseline err',err,'dist',ch);assert err.max()<.0002 and ch<.0001
np.savez_compressed('p725.npz',ids=I,err=err,ch=ch,ap=t.cat(aps).cpu().numpy(),shift=t.cat(change).cpu().numpy(),delta=t.cat(delta).cpu().numpy(),hashes=[m['ref'][0],m['sha'],cache['p'][0],cache['ref'][0]]);print('done')

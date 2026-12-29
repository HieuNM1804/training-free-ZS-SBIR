import torch as t,numpy as np,sys,json,hashlib
from pathlib import Path
t.set_grad_enabled(False);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=False;t.manual_seed(42)
k=int(sys.argv[1]);meta=json.loads(Path('cache.json').read_text());I=np.arange(83)[k::2];half=t.randperm(49)[:24]
def load(name,dims):
 p=Path(name+'.bin');assert hashlib.sha256(p.read_bytes()).hexdigest()==meta[name][0]
 a=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(len(I),16,*dims,13,512)).cuda();assert (a[...,:12,:].sum(-2)-a[...,12,:]).norm(dim=-1).max()<2e-5
 return a
G=t.empty(83,16,13,512,device='cuda')
for h in [0,1]:
 d=Path.cwd().parent/str(h);p=d/'photo.bin';assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((d/'cache.json').read_text())['photo'][0]
 G[h::2]=t.from_numpy(np.memmap(p,mode='c',dtype='f4').reshape(-1,16,13,512).copy()).cuda()
G=G.flatten(0,1);X=load('ref',[2]);norm=t.nn.functional.normalize


g=G[:,12];V=[];ap=[];drop=[]
for h,cl in enumerate(I):
 x=X[h];q=x[:,:,12].reshape(32,512);c=x[:,:,:12].reshape(384,512)
 Q=x[:,:,12:13];C=x[:,:,:12];prom=norm(Q-C,dim=3)
 c=(C-(Q*C).sum(-1,keepdim=True)*Q).reshape(384,512)
 flip=((prom.reshape(384,512)@g.T+1)*.5).cpu().topk(1328).indices
 good=(flip//16==int(cl)).float();drop.append(((good*good.cumsum(1)/t.arange(1,1329)).sum(1)/16).view(16,2,12).numpy())
 sc=t.stack([g@r for r in q]);hc=(c@g.T).view(16,2,12,-1)
 assert (hc.sum(2).flatten(0,1)).abs().max()<1e-5
 s=((sc+1)*.5).cpu();order=s.topk(1328).indices;rk=order.argsort(-1).view(16,2,-1).cuda()+1
 hit=(order//16==int(cl)).float();ap.append(((hit*hit.cumsum(1)/t.arange(1,1329)).sum(1)/16).numpy());u=16*int(cl)
 ker=lambda z:z[...,u:u+16,None]-t.cat([z[...,:u],z[...,u+16:]],-1).unsqueeze(-2)
 M=ker(hc);D=ker(s.cuda().view(16,2,-1));pos=rk[...,u:u+16,None]
 W=((D<0)&(~t.eye(16,dtype=t.bool,device='cuda')[:,None,:,None])).double()/(16.*pos)
 a=t.arange(16,device='cuda');Z=M.mean(1);ctrl=(Z.sum(0)[None]-Z-Z[a,:,a,:].transpose(0,1)[None])/14
 p=M.flip(1);r=ctrl[:,None];w=W[:,:,None]
 def sumw(z):return (w*z).sum((0,1,3,4))
 base=1-t.eye(16,device='cuda')[:,None,None,:,None];disc=(M*base).sum((0,1,3,4))/(32*15*1312)
 V.append(t.stack([sumw(M),sumw(p),sumw(r),sumw(p-r),sumw((p-r).square()),disc,(M.square()*base).sum((0,1,3,4))/(32*15*1312),x[:,:,:12].norm(dim=-1).mean((0,1)),W.sum().expand(12)]).cpu().numpy())
np.savez_compressed('d627.npz',v=V,ids=I,ap=ap,drop=drop);print('done')


from .role_bleader import t,np,io,nt,planes,wb,normalize,os,metric
@t.inference_mode()
def run(k):
 v=wb.setup().visual;r,c=nt.cached();g=t.tensor(r['g'],device='cuda');src=t.tensor(r['s'],device='cuda').long();y=g[src];D={}
 A=[];B=[]
 for j in 'qg':
  path=io.META/f'trace601_{j}.pt';D[j]=io.sha(path);a=t.load(path,weights_only=True,mmap=True,map_location='cpu')[:,-1].contiguous().cuda();A.append(a);B.append(v.ln_post(a))
 a=t.cat(A);b=t.cat(B);P=v.proj.double();U,L=t.linalg.qr(P,mode='complete');D['err']=float((U[:,512:].T@P).abs().max());U=U.float()
 gen=t.Generator().manual_seed(42);T=t.linalg.qr(t.randn(768,768,generator=gen,dtype=t.double))[0].cuda().float()
 masks={}
 for h in ('BW' if k=='B' else 'N'):
  p,R,*_=planes(h,c,c['g'].cuda());masks[h]=(p.argmax(1),R.argmax(1));del p,R,_
 for j,x in enumerate([a,b,b@U[:,:512],b@U[:,512:],b@T[:,:512],b@T[:,512:],t.cat([c[i].cuda() for i in 'qg'])]):
  q,z=normalize(x,dim=1).split([len(y),len(g)]);C,F=[t.stack([v1[l==i].double().mean(0) for i in range(25)]) for v1,l in [(q,y),(z,g)]];D['D'+str(j)]=t.cdist(C,F).square().cpu().numpy()
  rows=[]
  for i in range(0,len(y),64):
   sl=slice(i,i+64);s=q[sl]@z.T;hit=y[sl,None]==g;u=s.gather(1,src[sl,None]);auc=(((s<u)*hit).sum(1)+.5*(((s==u)*hit).sum(1)-1))/(hit.sum(1)-1)
   rank=((s.cpu()+1)*.5).clamp(min=t.finfo(s.dtype).eps,max=1.).topk(len(g),1).indices.cuda();ok=hit.gather(1,rank)
   def ap(m):
    h=ok&m
    return (h*h.cumsum(1)/m.cumsum(1).double().clamp_min(1)).sum(1)/h.sum(1).clamp_min(1)
   rows.append(t.stack([ap(t.ones_like(ok)),auc]+[ap((w[sl,None]!=e).gather(1,rank)) for w,e in masks.values()],1).cpu())
  D[str(j)]=t.cat(rows).numpy();print(j,D[str(j)].mean(0),flush=True)
 np.savez_compressed(io.OUT/('role_'+k.lower()+'project.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')

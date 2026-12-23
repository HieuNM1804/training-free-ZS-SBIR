"""Diagnostic only. Extract linear name responses before positive normalizations."""
from .role_bpolar import t,np,io,nt,wb,os,pv,metric

@t.inference_mode()
def run(k):
 v=wb.setup().visual;r,c=nt.cached();D={};ln=v.ln_post
 b=ln.bias.double()[None,:]@v.proj.double()
 for j,side in enumerate('qg'):
  path=io.META/f'trace601_{side}.pt';D['file'+side]=io.sha(path)
  h=t.load(path,weights_only=True,mmap=True,map_location='cpu')[:,-1].contiguous().cuda()
  z=t.nn.functional.layer_norm(h,(768,),eps=ln.eps)
  x=(z.double()*ln.weight.double())@v.proj.double()
  for tag in ('BW' if k=='B' else 'N'):
   if tag=='B':
    m=pv.rebuild(*c['W'])
    if j:A=m.output_atoms.T
    else:
     I=t.eye(512,dtype=t.double,device=x.device);a=I-m.domain@m.domain.T;e=a@(I-m.common@m.common.T)
     D['fraction']=t.stack([((b@w).norm()/b.norm())**2 for w in [a,e]]).cpu().numpy()
     A=((e@m.input_basis)*m.input_scale)@m.atoms.T
   else:A=c[tag][j].cuda().double().T
   A=A-A.mean(1,keepdim=True);bias=b@A
   ctrl=bias[:,np.random.default_rng(42).permutation(A.size(1))]
   rows=[]
   for u in x.split(256):
    L=u@A;F=L+bias;U=L.square().sum(1);V=bias.square().sum()
    top=L.argmax(1);after=F.argmax(1);shuf=(L+ctrl).argmax(1)
    vals=[top,after,shuf]
    for w in [bias,ctrl]:
     prod=(L*w).sum(1);vals.extend([prod/(U*V).sqrt(),1-(L+w).square().sum(1)/U,-prod/V])
    vals.append(((F-L)-bias).abs().amax(1));rows.append(t.stack(vals,1).cpu())
   D[tag+side]=t.cat(rows).numpy();print(tag,side,D[tag+side][:,3:].mean(0),flush=True)
 np.savez_compressed(io.OUT/('role_'+k.lower()+'offset.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),ev=io.sha(metric.evaluate.__file__),ck=io.visual.CHECKPOINT_SHA,**D)
if __name__=='__main__':run('B')

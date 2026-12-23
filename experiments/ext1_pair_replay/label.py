"""Leave entire source out. Labels used only to falsify the class displacement explanation."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_pair_replay.rivals import count

@torch.inference_mode()
def run():
    io.setup();ref=np.load(io.OUT/'readgate.npz');q,g=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(ref['cache'])==[io.sha(q),io.sha(g)]
    Q,G=[torch.load(f,map_location='cuda',weights_only=True) for f in (q,g)]
    _,gl,src=io.labels();gl=gl.cuda();s=src.cuda();c=gl[s];x=Q['10'].double();y=Q['11'].double();gallery=G['11'].double()
    def grouped(t,l):
        return t.new_zeros((int(l.max())+1,t.size(1))).index_add_(0,l,t)[l]
    a=torch.cat([x,y-x,torch.ones_like(x[:,:1])],1);same=grouped(a,s);other=grouped(a,c)-same
    assert (other[:,-1]>0).all()
    p,d=(other[:,:-1]/other[:,[-1]]).chunk(2,1)
    rest=a.sum(0)-same;pc=p-rest[:,:512]/rest[:,[-1]]
    dot=lambda u,v:(u*v).sum(1,keepdim=True)
    u=normalize(x);v=normalize(y-dot(u,y)*u);D=d-dot(d,u)*u;length=d.norm(dim=1,keepdim=True)
    proj=dot(d,u)*u+dot(d,v)*v;perp=d-proj
    assert dot(u,perp).abs().max()<1e-9 and dot(v,perp).abs().max()<1e-9
    out=[]
    for r in [x,y,x+d,x+normalize(p)*length,x+normalize(pc)*length,x+proj,x+perp]:
        scores=[]
        for i in range(0,len(c),64):
            sl=slice(i,i+64);scores.append(1-count(r[sl]@gallery.T,c[sl],gl).sum(1))
        out.append(torch.cat(scores))
    values=torch.stack(out).cpu().numpy()
    geo=torch.cat([dot(v,normalize(D)),dot(proj,proj)/dot(d,d),dot(perp,perp)/dot(d,d),dot(normalize(d),normalize(pc))],1)
    print(values.mean(1),geo.mean(0),abs(values[:2]-ref['x'][[1,3],:,0]).mean(1))
    np.savez(io.OUT/'label.npz',x=values,geo=geo.cpu().numpy(),code=io.sha(__file__),dependency=io.sha(io.ROOT/'experiments/ext1_pair_replay/rivals.py'),ref=io.sha(io.OUT/'readgate.npz'))
if __name__=='__main__':run()

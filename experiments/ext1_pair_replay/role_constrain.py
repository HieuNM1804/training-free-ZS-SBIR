"""Constrain conditional odds on words with likelihood at most the prior. No labels."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,role_secant as se

def constrained(P,L,mu):
    low=P<=mu;mass=(P*low).sum(1,keepdim=True)
    assert (mass>0).all() and (mass<1).all()
    prob=(P*low)/mass
    free=(P*~low)@L.T
    return free+mass*(prob@L.log().T).exp()

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    q=c['q'].cuda();g=c['g'].cuda()
    P=rm.embed(q,T[0],mu,True);L=rm.embed(g,T[1],mu,True)/mu
    assert L.min()>0
    outs=[];checks=[];logs=L.log()
    for x in P.split(128):
        y=constrained(x,L,mu);ub=x@L.T;lb=(x@logs.T).exp()
        checks.append(torch.stack([(lb/y-1).amax(),(y/ub-1).amax()]))
        outs.append((y*mu.min()).cpu())
    K=torch.cat(outs);err=torch.stack(checks).amax(0).tolist()
    assert max(err)<.001 and K.min()>0 and K.max()<=1,err
    del P,L,logs,outs
    Q=rm.embed(q,T[0],mu,False);G=rm.embed(g,T[1],mu,False)
    Z=torch.cat([(x@G.T).cpu() for x in Q.split(64)])
    rows=[];print('bounds',err,flush=True)
    for i,v in enumerate([Z,K]):
        assert v.min()>0 and v.log().abs().max()<64
        rows.extend([se.assess(v,str(i)),se.assess(v.log()/64,str(i)+' log')])
    np.savez_compressed(io.OUT/'role_constrain.npz',a=np.stack(rows),err=err,code=io.sha(__file__),rm=io.sha(rm.__file__),sec=io.sha(se.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()

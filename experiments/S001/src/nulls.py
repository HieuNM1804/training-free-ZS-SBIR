"""Post-hoc replacement nulls. Neither class counts nor ranks enter a candidate score."""
from pairmetrics import *
@t.inference_mode()
def run(split):
    m,y,p,src=metadata();q=readfeat('q_fp');s=q@readfeat('p_fp').T
    old,_=pairs(s,y,p,src);a=p[old];cnt=p.bincount();seen=t.zeros(len(y),len(cnt),device=p.device,dtype=t.bool).scatter_(1,a,True)
    avail=len(p)-cnt[y]-20;mass=((seen*cnt).sum(1)-20).double()/avail
    # Estimate exact expectation if the new entries were sampled from FP ranks 21 through 200 among negatives.
    near=[]
    for i,b in enumerate(s.split(256)):
        j=slice(256*i,256*i+len(b));xx=b.masked_fill(p[None]==y[j,None],-10);xx.scatter_(1,old[j],-10)
        near.append(seen[j].gather(1,p[xx.topk(180,1).indices]).double().mean(1))
    near=t.cat(near);out={}
    for key in ['gray','border_sim','soft']:
        v,_=pairs(q@readfeat('p_'+key).T,y,p,src);repl=~(v[:,:,None]==old[:,None,:]).any(2);n=repl.sum(1);actual=(repl&seen.gather(1,p[v])).sum(1)
        out[key]=t.stack([n,actual,n*mass,n*near,seen.sum(1)],1).cpu().numpy();log(key,out[key].sum(0)/n.sum().item())
    np.savez_compressed('nulls.npz',**out);log('done')
if __name__=='__main__':run(sys.argv[1])

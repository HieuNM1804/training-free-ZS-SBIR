"""Same score matrix, both AP cutoffs, alternatives fixed before inspecting this diagnostic."""
from pairmetrics import *
@t.inference_mode()
def go(split):
    m,l,p,src=metadata();q=readfeat('q_fp');b=readfeat('p_fp');g=readfeat('p_gray');s=q@b.T;hn,hp=pairs(s,l,p,src);out={}
    for key,photo in [('fp',b),('gray',g),('gray_avg',F.normalize(b+g)),('soft',readfeat('p_soft')),('border_sim',readfeat('p_border_sim'))]:
        z=q@photo.T;tab=[]
        for i,x in enumerate(z.split(192)):
            j=slice(i*192,i*192+len(x));right=l[j,None]==p[None];ids=x.argsort(dim=1,descending=True,stable=True);rel=right.gather(1,ids).float();cum=rel.cumsum(1);num=(cum/t.arange(1,len(p)+1,device=q.device)*rel).cumsum(1)
            def ap(k):return 100*num[:,k-1]/cum[:,k-1].clamp_min(1)
            other=right.clone();other.scatter_(1,src[j,None],False);pos=(x*other).sum(1)/other.sum(1);fixed=x.gather(1,hn[j]).mean(1);v,who=x.masked_fill(right,-10).topk(20,1);fresh=v.mean(1);overlap=(who[:,:,None]==hn[j,None,:]).any(2).float().mean(1)
            tab.append(t.stack([ap(len(p)),ap(200),cum[:,99],cum[:,199]*.5,pos,fixed,fresh,overlap],1).cpu().numpy())
        a=np.vstack(tab)
        for k in [0,1]:
            ix,ref=ref_eval(z,l,p,'sketchy_'+str(k+1));assert np.abs(ref-a[ix][:,[k,k+2]]).max()<.0002
        out[key]=a;log(key,a.mean(0,dtype=float))
    np.savez_compressed('cutoff.npz',**out);log('done')
if __name__=='__main__':go(sys.argv[1])

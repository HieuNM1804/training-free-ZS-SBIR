"""Post-hoc. Were replacement negatives from the same classes?"""
from pairmetrics import *
@t.inference_mode()
def run(split):
    m,l,p,src=metadata();q=readfeat('q_fp');b=readfeat('p_fp');base=q@b.T
    wrong,_=pairs(base,l,p,src);out={}
    for name in ['gray','border_sim','soft']:
        alt=q@readfeat('p_'+name).T;new,_=pairs(alt,l,p,src)
        old_classes=p[wrong];new_classes=p[new]
        replacement=~(new[:,:,None]==wrong[:,None,:]).any(2)
        novel=~(new_classes[:,:,None]==old_classes[:,None,:]).any(2)
        count=replacement.sum(1);brand=novel.sum(1)
        stats=[]
        for i,bt in enumerate(base.split(128)):
            j=slice(i*128,i*128+len(bt));neg=l[j,None]!=p[None];scores=bt.masked_fill(~neg,-10);ranks=scores.argsort(1,descending=True).argsort(1).gather(1,new[j])+1
            stats.append(t.stack([count[j],brand[j],(ranks>200).sum(1),(new_classes[j,0]!=old_classes[j,0]).long(),(new[j,0]!=wrong[j,0]).long(),(ranks[:,0]>200).long()],1).cpu().numpy())
        out[name]=np.vstack(stats);s=out[name].sum(0);assert (out[name][:,0]>=out[name][:,1]).all();log(name,s, (s[0]-s[1])/s[0],s[2]/s[0])
    np.savez_compressed('replace.npz',**out);log('done')
if __name__=='__main__':run(sys.argv[1])

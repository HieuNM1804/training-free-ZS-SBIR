"""Retrospective control on cached Ext-1 AP. No retrieval across sketches."""
from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');src=r['s'];y=r['g'][src];ix=np.arange(len(src))
    for letter in 'bn':
        f,g=[d/('role_'+letter+k+'.npz') for k in ('axis','noun')];v=np.load(g);raw=np.load(f)
        assert v['ref']==sha(f) and raw['ref']==sha(d/'native_support.npz')
        a=raw['data'][:,:12].reshape(len(y),3,4)[:,:,[0,2]];a=a-a[:,:1];act=a[:,:,0].argmax(1)
        name=v['idx'];w=v['weight'].astype(float);assert np.allclose(w,raw['data'][:,-1])
        def ci(label,u,z=ix):
            n=np.bincount(y[z],minlength=25);C=np.stack([np.bincount(y[z],t,minlength=25) for t in u.reshape(len(z),-1).T],1)
            out=100*(W@C)/(W@n)[:,None];lo,hi=np.quantile(out[1:],[.025,.975],axis=0)
            print(label,' '.join('%+.4f [%.4f, %.4f] %d/25'%row for row in zip(out[0],lo,hi,(C>0).sum(0))))
        print(letter,sha(f),sha(g));ci('perfect',a[ix,act]);groups={}
        for j,k in enumerate(name):groups.setdefault(k,[]).append(j)
        for k,tags in [('name',name),('class+name',y*40000+name)]:
            _,c=np.unique(tags,return_inverse=True);s=np.zeros((c.max()+1,3));np.add.at(s,c,a[:,:,0]);ci(k,a[ix,s.argmax(1)[c]])
        seen=[]
        for z in groups.values():
            z=np.array(z)
            for j in z:
                sib=z[(src[z]==src[j])&(z!=j)];other=z[src[z]!=src[j]];cls=other[y[other]==y[j]]
                if not len(sib) or not len(cls):continue
                def match(h,ref=0):return h[np.abs(np.abs(w[h]-w[j])-ref).argmin()]
                b=match(sib);seen.append([j,b,match(cls),match(other),match(cls,abs(w[b]-w[j]))])
        z,*ids=np.array(seen).T;print('pairs',len(z),len(z)/len(y),len(np.unique(y[z])))
        ci('eligible perfect',a[z,act[z]],z);delta=[]
        for key,k in zip(('peer','class','global','matched'),ids):
            x=a[z,act[k]];delta.append(x);print(key,'gap',abs(w[z]-w[k]).mean(),'same action',(act[z]==act[k]).mean());ci(key,x,z);ci('plus minus',np.c_[x[:,0].clip(min=0),x[:,0].clip(max=0)],z)
        ci('peer over matched',delta[0]-delta[-1],z)
if __name__=='__main__':main()

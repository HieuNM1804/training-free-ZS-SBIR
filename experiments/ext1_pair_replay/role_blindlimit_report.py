from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];y=r['g'][s];n=np.bincount(s);u=np.flatnonzero(n>1);ix=np.arange(len(y))
    def ci(tag,x,lab=y):
        v=np.bincount(lab,weights=x);b=np.bincount(lab);w=100*(W@v)/(W@b)
        print(tag,np.round([w[0],*np.quantile(w[1:],[.025,.975])],4),sum(v>0))
    for k in 'BWN':
        stem='role_'+('n' if k=='N' else 'b');a=np.load(d/(stem+'blindrel.npz'));b=np.load(d/(stem+'onepanel.npz'))
        assert a['ref']==b['ref']==sha(d/'native_support.npz');print(k);choices=[]
        for seed in [43,44]:
            z=k+str(seed);top=a[z][:,:,0].argmax(1);diff=b[z][:,1:17]-b[z][:,0,None]
            choices.append(diff[ix,top]);ci('oracle drop top group '+z,diff[ix,top].clip(0));ci('oracle drop any single group '+z,diff.max(1).clip(0))
        if k=='W':continue
        q=np.load(d/(stem+'axis.npz'));assert q['code']==sha(p.with_name(stem+'axis.py')) and q['ref']==a['ref']
        v=q['data'].astype(float);assert np.abs(v[:,0]-r[k][:,0]).mean()<1e-6
        change=v[:,8]-v[:,0];head=v[:,4]-v[:,0];positive=change.clip(0)
        ci('exact head drop oracle',positive);ci('exact head drop harm',(-change).clip(0));ci('head only oracle',head.clip(0));ci('either oracle',np.maximum(positive,head));ci('fraction helped',1.*(change>0))
        ci('equal source drop oracle',(np.bincount(s,weights=positive)[u]/n[u]),r['g'][u])
        for j,x in enumerate(choices):
            ci('sign agreement'+str(j),1.*(x*change>0));ci('drop if group improves'+str(j),change*(x>0))
        print('quantiles',100*np.quantile(positive,[.5,.75,.9,.95,.99,1]))
if __name__=='__main__':main()

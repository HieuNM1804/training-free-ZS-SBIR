from .role_readspread_report import p,d,np,sha,W

def main():
    r=np.load(d/'native_support.npz');s=r['s'];g=r['g'];n=np.bincount(s);u=np.where(n>1)[0];lab=g[u]
    for k in 'BN':
        stem='role_'+k.lower();v=np.load(d/(stem+'exchangetop.npz'));m=np.load(d/(stem+'noun.npz'))
        assert v['code']==sha(p.with_name('role_bexchangetop.py')) and v['ref']==sha(d/'native_support.npz')
        assert np.array_equal(m['idx'],v[k+'top']);w=m['weight'];a,b=v['a'],v['b'];A,B=np.split(v[k],2)
        def stat(tag,h):
            avg=np.bincount(s[a],weights=h)[u]/(n[u]*(n[u]-1)/2);q=np.bincount(lab,weights=avg);den=np.bincount(lab);ci=100*(W@q)/(W@den)
            print(k,tag,np.round([ci[0],*np.quantile(ci[1:],[.025,.975])],4),sum(q>0))
        da=A[:,1]-A[:,0];db=B[:,1]-B[:,0];z=np.sign(w[b]-w[a]);net=(da+db)/2
        advantage=(da-db)/2
        pick=net/2+z*advantage/2
        assert np.allclose(pick,np.where(z>0,da/2,np.where(z<0,db/2,net/2)))
        stat('random',net/2);stat('higher confidence',pick);stat('higher minus random',z*advantage/2)
        alt=((1+z)*(A[:,2]-A[:,0])+(1-z)*(B[:,2]-B[:,0]))/4
        stat('same recipient own second',alt);stat('same recipient partner minus own second',pick-alt)
        hi=((1-z)*(A[:,2]-A[:,0])+(1+z)*(B[:,2]-B[:,0]))/4
        stat('source interaction',pick-alt-((net-pick)-hi))
        stat('lower confidence',net-pick);stat('best single winner',(net+abs(advantage))/2)
        stat('own assignment optimal',1.*((da<=0)&(db<=0)))
        stat('one identity benefits both',1.*(da*db<0));stat('both benefit from swapping',1.*((da>0)&(db>0)))
        stat('identity advantage',abs(advantage));stat('mismatch cost',abs(net))
        for title,x in [('benefit',pick.clip(0)),('harm',(-pick).clip(0))]:stat(title,x)
if __name__=='__main__':main()

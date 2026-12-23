from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']];n=np.bincount(y)
    assert len(y)==14179 and len(g)==17100
    def ci(label,a,b):
        z=100*(W@a)/(W@b);print(label,'%.5f [%.5f, %.5f]'%(z[0],*np.quantile(z[1:],[.025,.975])))
    for key in 'VBN':
        i=int(key=='N');name='role_'+'bn'[i]+'crosshub';f=d/(name+'.npz');v=np.load(f)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['dev']==str(i) and v['base']==sha(d/'native_support.npz')
        print(key,sha(f),v['gpu'],v['x'],v['y'])
        ids,win,c,st,ties=[v[key+'_'+s] for s in ('ids','win','cost','stats','ties')]
        assert ((g[ids[:,0]]==y)&(g[ids[:,1]]!=y)).all()
        j=ids[:,2];bad=g[j]!=y;wrong=np.zeros_like(c,dtype=int)
        np.add.at(wrong,(y[bad],j[bad]),1)
        count=(wrong>0).sum(0);other=count[None,:]>(wrong>0).astype(int)
        assert np.allclose(st[:,0],c.sum(1)) and np.allclose(st[:,1],(c*other).sum(1))
        if key!='V':assert np.allclose(st[:,0],np.bincount(y,weights=1-r[key][:,0]),atol=.001)
        print('AP',100*(1-c.sum()/len(y)),'distinct',len(np.unique(j)),'tied',ties.sum(),'bad',bad.sum(),'max',count.max())
        print('wrong by class',np.bincount(g[j[bad]],minlength=25),'query sizes',n)
        ci('repeated wrong top1',(wrong*other).sum(1),wrong.sum(1));ci('AP share',st[:,1],st[:,0]);ci('AP points',st[:,1],n)
        ci('gallery share',st[:,2]*n,(len(g)-np.bincount(g))*n)
        assert np.array_equal(win[-1,0],win[-1,1])
        print('k sketch-best random photo-best random')
        for k,a in enumerate(win):print(k,' '.join('%.4f'%s for s in (a.sum(1)*100/len(y)).ravel()))
        for k in (23,24):
            for j in (0,1):
                for h in (0,1):ci((k,j,h),win[k,j,:,h]-win[k-1,j,:,h],n)
if __name__=='__main__':main()

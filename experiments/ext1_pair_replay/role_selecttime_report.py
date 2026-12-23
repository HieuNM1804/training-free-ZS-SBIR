from .role_tailword_report import data,np,p,d,sha,summary


def report():
    for k in 'BN':
        y,_,q,ids,_,_=data(k,True);tag='role_'+k.lower();rows=[]
        for name in ('selecttime','weakcls'):
            a=np.load(d/(tag+name+'.npz'))
            assert a['code']==sha(p.with_name('role_b'+name+'.py')) and a['caller']==sha(p.with_name(tag+name+'.py'))
            assert a['dev']==str(int(k=='N')) and a['ref']==sha(d/'native_support.npz') and a['ck']==np.load(d/'native_support.npz')['ck']
            if name=='selecttime':rows.extend(zip(a['idx'],a['values']))
            else:rows.append((a['idx'],a['values']))
        for stage,(I,x) in enumerate(rows):
            x=x.astype(float);assert np.diff(x[stage,0],axis=1).max()<=0
            i,j=np.nonzero(I==ids[y,None]);ok=(j>=10)&(j<=31);i,j=i[ok],j[ok]
            print(k,'select',stage,len(i),'coverage',len(np.unique(y[i])))
            def show(tag,w):
                h=np.full(len(y),np.nan);h[i]=w;summary(y,tag,h)
            rank=1+(x[:,0,i,:]>x[:,0,i,j][:,:,None]).sum(2)
            for step,label in enumerate(('attention','MLP')):
                delta=x[step+1]-x[step]
                for offset in [-1,1]:
                    w=(1+np.sign(delta[:,:,][0,i,j]-delta[0,i,j+offset]))*.5
                    v=(1+np.sign(delta[1,i,j]-delta[1,i,j+offset]))*.5
                    show(label+str(offset),w);show('minus other',w-v)
                gain=rank[step]-rank[step+1]
                show('rise',gain>0);show('fall',gain<0);show('places/100',gain/100)


if __name__=='__main__':report()

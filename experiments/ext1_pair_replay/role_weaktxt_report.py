from .role_tailword_report import np,d,p,sha,summary,data


def report():
    for k in 'BN':
        tag='role_'+k.lower()+'weaktxt';a=np.load(d/(tag+'.npz'));r=np.load(d/('role_'+k.lower()+'tailword.npz'))
        assert a['code']==sha(p.with_name('role_bweaktxt.py')) and a['caller']==sha(p.with_name(tag+'.py'))
        assert a['ref']==r['ref']==sha(d/'native_support.npz') and a['ck']==r['ck'] and a['dev']==str(int(k=='N'))
        y,_,q,ids,_,_=data(k,True);A=r['ap'];I=a['idx'].astype(int);assert np.array_equal(I,r['idx'])
        i,j=np.nonzero(I==ids[y,None]);mask=(j>=10)&(j<32);i,j=i[mask],j[mask]
        def panel(tag,z):
            x=np.full(len(y),np.nan);x[i]=z;summary(y,tag,x)
        print(k,a['gpu'],len(i));stat=[]
        for label,x in zip(('photo','difference','other'),a['values']):
            v=x[i,j];s=[]
            for h in (-1,1):
                u=x[i,j+h];win=(np.sign(v-u)+1)/2;panel(label+str(h),win);s.append(win)
            pred=x[:,10:32].argmax(1)+10
            panel(label+' top',pred[i]==j)
            summary(y,label+' loss',A[:,0]-A[np.arange(len(y)),pred+1])
            stat.append(np.stack(s))
        for h,z in zip(('prev','next'),stat[1]-stat[2]):panel('real minus other '+h,z)


if __name__=='__main__':report()

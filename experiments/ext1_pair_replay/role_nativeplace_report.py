from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz');n=np.bincount(r['g'][r['s']]);assert len(n)==25 and n.sum()==14179 and len(r['g'])==17100
    def ci(label,x):
        u=100*(W@x)/(W@n)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],0)
        print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(x>0).sum(0))))
    for i,letter in enumerate('bn'):
        name=('role_bplace','role_nplacechunk')[i];f=d/(name+'.npz');v=np.load(f)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev']
        assert v['ref']==sha(d/'native_support.npz') and v['dev']==str(i)
        assert v['body']==v['code'] and v['ck']==r['ck'] and v['wb']==sha(p.with_name('role_writebind.py'))
        print(name,sha(f),v['ck'],v['gpu']);print('max, mae',v['maxerr'],v['mae']);print('checks',v['check']);print('cosC tvC cosU tvU changedC changedU',v['chg'])
        assert v['check'].max()<5.e-5 and v['check'][:,[1,2,4]].max()<1.e-12
        assert v['maxerr'].max()<5.e-5 and v['mae'].max()<2.e-7
        a,b,c,e,f=v['sums'].transpose(1,0,2)
        other=np.load(d/('role_'+letter+'birth.npz'))['sums'][:,0];assert abs((other-a).sum(0)).max()/n.sum()<1e-6
        ci('baseline',a)
        for key,h,u in [('sketch',b,c),('photo',e,f)]:
            for s,x in [('C',h),('U',u),('A-C',a-h),('C-U',h-u),('A-U',a-u),('common excess',2*h-a-u)]:ci(key+' '+s,x)
        ci('photo minus sketch common',e-f-b+c)
        ci('photo minus sketch individual',b-e)
if __name__=='__main__':main()

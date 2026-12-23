from .role_readspread_report import p,d,sha,np,W

def main():
    r=np.load(d/'native_support.npz')
    n=np.bincount(r['g'][r['s']]);assert n.sum()==14179 and len(r['g'])==17100
    def ci(label,x):
        u=100*(W@x)/(W@n)[:,None];lo,hi=np.quantile(u[1:],[.025,.975],axis=0)
        print(label,' '.join('%+.5f [%.5f, %.5f] %d/25'%row for row in zip(u[0],lo,hi,(x>0).sum(0))))
    for i,l in enumerate('bn'):
        name='role_'+l+'expfull';f=d/(name+'.npz');v=np.load(f);a=v['sums'].transpose(1,0,2)
        assert v['code']==sha(p.with_name(name+'.py')) and v['ev']==r['ev'] and v['dev']==str(i) and v['base']==sha(d/'native_support.npz')
        assert v['err'].max()<1e-5 and v['mae'].max()<1e-7 and a.shape==(6-i,25,4)
        print(name,sha(f),v['err'],v['mae'])
        L,Q,G,E,T=a[:5]
        for key,x in [('baseline',a[-1]),('L',L),('Q',Q),('G',G),('E',E),('T',T),('exp',E-L),('norm',T-E),('query',(Q-L+E-G)/2),('photo',(G-L+E-Q)/2)]:ci(key,x)
if __name__=='__main__':main()

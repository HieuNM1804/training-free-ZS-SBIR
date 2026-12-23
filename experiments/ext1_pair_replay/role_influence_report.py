"""Local influence, actual simultaneous intervention and role conflict."""
from .role_leader_report import d,p,sha,np,r,y,ci

def report(h):
    k='n' if h=='N' else 'b';ref=d/f'role_{k}leader.npz';a=np.load(ref)
    f=d/f'role_{k}influence.npz';b=np.load(f)
    assert b['ref']==sha(ref) and b['code']==sha(p.with_name('role_binfluence.py'))
    assert all(a[key]==b[key] for key in ['dev','ck','ev','gpu'])
    num,err=b[h+'test'];assert num>=60 and 0<=err<1e-10
    eff=b[h+'effect'].astype(float)*100/len(y);net=eff.sum(1)
    assert eff.shape==(2,2,17100) and np.isfinite(eff).all() and (eff[1]>=eff[0]-1e-10).all()
    base=a[h+'S'][0,:,0].astype(float);rev=a[h+'swap'];gap=a[h+'gap']
    print(h,sha(f),int(num),'checks %.3g'%err)
    for j in (0,1):
        pos=net[j]>0;wrong,right=eff[j];both=(wrong>0)&(right<0)
        print('choice',j,'n',pos.sum(),'joint roles',both.sum(),'joint share %.5f'%(wrong[both].sum()/wrong[wrong>0].sum()))
        print('signed wrong/right if all %.5f %.5f if selected %.5f %.5f net %.5f'%(wrong.sum(),right.sum(),wrong[pos].sum(),right[pos].sum(),net[j,pos].sum()))
        print('share selected rev/stable, mean gap selected/rest %.5f %.5f %.6f %.6f'%(pos[rev].mean(),pos[~rev].mean(),gap[pos].mean(),gap[~pos].mean()))
        ci('simultaneous',b[h+'S'][j,:,0].astype(float),base)
if __name__=='__main__':
    for h in 'BWN':report(h)

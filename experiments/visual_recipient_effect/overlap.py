"""Matched redraw diagnostics. Post hoc. No rankings computed here."""
from sides import *
# Use direct P minus Q to avoid spuriously correlating two changes with the same FP.
def same(x,y):
    same=(x*y>0);test=(x*y!=0);u=np.sign(x);v=np.sign(y)
    cross=np.zeros(25);valid=np.zeros(25)
    for i in range(25):
        ix=bs.y==i; a=u[ix];b=v[ix];m=ix.sum()
        cross[i]=sum((a==r).sum()*(b==r).sum()for r in (-1,1))-(same[ix]).sum()
        valid[i]=(a!=0).sum()*(b!=0).sum()-test[ix].sum()
        cross[i]/=m-1;valid[i]/=m-1
    weights=np.vstack([np.ones(25),bs.draws]);
    def info(x):return [x[0],*np.quantile(x[1:],[.025,.975])]
    aa=weights@bs.total(same)/(weights@bs.total(test));ab=weights@cross/(weights@valid)
    return dict(matched=info(100*aa),different=info(100*ab),excess=info(100*(aa-ab)),same_gain=int(((x>0)&(y>0)).sum()),same_loss=int(((x<0)&(y<0)).sum()),discordant=int((x*y<0).sum()),ties=int((~test).sum()),magnitude=stat(np.abs(x-y)))
results={k:same(l,r)for k,(l,r) in dict(sketch=(q-f,q1-f),photo=(p-f,p1-f),side_full=(p-q,p1-q1),side_off=(p-q,p0-q0),gap_separate=(p1-q1,p0-q0),removed_component=(p-p1,q-q1)).items()}
write('effects.json',results)
for k,z0 in results.items():print(k,np.round(z0['matched'],3),np.round(z0['different'],3),np.round(z0['excess'],3),[z0[x]for x in ('same_gain','same_loss','discordant','ties')])

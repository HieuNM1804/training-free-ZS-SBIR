import numpy as np

def stats(x,bs):
    z=x.mean(1);ans={}
    for name,h in zip(['all','top','middle','deep'],[z.sum(1),*z.transpose(1,0,2)]):
        y=bs.total(h).T;mass=y[0]+y[1]
        def frac(i,den):return bs.ci(100*y[i],den)
        ans[name]=dict(loss=bs.ci(100*mass),tie=frac(1,mass),H1=frac(2,mass),H2=frac(3,y[2]),H3=frac(6,y[5]),otherSide=frac(7,y[5]),H4=frac(9,y[8]),control=frac(10,y[8]),new=frac(4,mass),sameFP=frac(5,mass),sameB10A11=frac(11,mass),fixedFP=frac(12,mass),fixed10=frac(13,mass),fixedA=frac(14,mass),persistP01=frac(15,mass),fixedNP=frac(16,mass),gap=bs.ci(y[17],mass),gapC=bs.ci(y[18],mass),gapSrc=bs.ci(y[19],mass),sourceVsRandom=bs.ci(100*(y[9]-y[10]),y[8]))
    t=x.sum((0,2)).T;ans['seeds']=100*np.stack([t[2]/(t[0]+t[1]),t[3]/t[2],t[6]/t[5],t[9]/t[8]])
    ans['passed']=[bool(ans['all'][f'H{i}']['ci95'][0]>50) for i in range(1,5)]
    print(ans['passed'],ans['seeds']);return ans

"""P115b. Same B00 - FP score delta. Change only which errors are inspected."""
from report import Bootstrap,D,MODES,load,write,read,sha,np,Path
from path_pairs import BASES

def totals(t,i,j):
    a=t[:,i,1:9]-t[:,j,1:9]
    pos,neg,pp,nn=a.reshape(len(t),2,4).transpose(2,1,0)
    return dict(error_margin=pos-neg,all_margin=pp-nn,hard_positive=pp-pos,
                hard_negative=neg-nn,shortfall=pp-pos+neg-nn,negative_excess=neg-nn-pp+pos)

def anchors(meta,z,b):
    assert sha((D/'anchors.md').read_bytes())=='e34e97c8d7d62e559a41795dcd47af58378e5e3c3a3bf55ea59bc2bb8c36515c'
    old=read(D/'loss_account.json')['B00-FP']
    output={}
    for i,k in enumerate(BASES):
        x=z['path_data'][:,i];den=b.total(x[:,k,0]);o=output[MODES[k]]={}
        effects={MODES[j]+'-FP':totals(x,j,1) for j in [5,10,13,6,8,2]}
        effects['P01-Psham']=totals(x,6,8)
        effects['cross']={name:a-effects['P00-FP'][name]-effects['Q00-FP'][name] for name,a in effects['B00-FP'].items()}
        for name,g in effects.items():
            obj=o[name]={}
            for a,scale in enumerate(('raw','standard')):
                if name=='cross' and a:continue
                r=obj[scale]={m:b.ci(b.total(v[a]),den) for m,v in g.items()}
                if name=='B00-FP':
                    if k==1:
                        for m,s in r.items():np.testing.assert_allclose(s['ci95'],old[scale][m]['ci95'],atol=1e-13)
                    print(MODES[k],scale,[(m,round(v['mean'],6),np.round(v['ci95'],6).tolist(),v['up']) for m,v in r.items()])
        o['passes']=all(o['B00-FP'][s][m]['ci95'][0]>0 for s in ['raw','standard'] for m in ['hard_negative','shortfall','negative_excess'])
    write('anchors.json',output)
if __name__=='__main__':
    m,z=load();anchors(m,z,Bootstrap(z['class_ids']))

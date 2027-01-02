"""Complementarity of pre-existing, independent scores. Labels enter only in evaluation."""
from fp_reflection import patch_ap
from matched_grade import family
from direct_core import init,features,t,np,labels,interval,post,verified,save
from direct_verify import replay
from ranking_depth import measure
import time,json
from pathlib import Path

KEYS=('fp_raw','fp_four','p376_raw','p376_four','near')


def explain(j,ap,maps,names,label):
    F,A,B,C,N=[maps[k][:,0] for k in KEYS]
    best=ap.max(1)
    third=np.sort(ap,axis=1)[:,-3:].mean(1)
    peak=np.maximum.reduce([F,A,B,C])
    all50=np.maximum(best,F)
    u=np.maximum(peak,best)
    raw=np.maximum(F,B)
    common=(F<50)&(B<50)
    masks={'all':F>=0,'common':common,'fp_hard_only':(F<50)&(B>=50),
           'p376_hard_only':(F>=50)&(B<50),'neither':(F>=50)&(B>=50),
           'common_four':peak<50,'all_below_50':u<50}
    delta=dict(patch_vs_fp=all50-F,extra_vs_peak=u-peak,patch_vs_c=np.maximum(best,C)-C,
               near_vs_fp=N-F,top3_vs_fp=third-F,top3_extra=np.maximum(peak,third)-peak,
               drawing_fp=A-F,drawing_p376=C-B,fp_or_four=np.maximum(F,A)-F,
               p376_or_four=np.maximum(B,C)-B,direct_vs_fp=peak-F,
               direct_vs_p376=peak-B,peak_vs_c=peak-C,raw_vs_p376=raw-B,
               recover_p376=100-C,loss_fp=100-F)
    levels={**{k:v[:,0] for k,v in maps.items()},'peak':peak,'best_patch':best,
            'fp_or_best':all50,'with_patch':u,'top3':third}
    oracle={k:interval(v,label) for k,v in levels.items()}
    groups={}
    for tag,mask in masks.items():
        assert mask.any()
        groups[tag]=dict(n=int(mask.sum()),rate=float(mask.mean()*100),
            above50=int(((best>=50)&mask).sum()),above80=int(((best>=80)&mask).sum()),
            improve10=int(((best>=peak+10)&mask).sum()),
            improve_fp10=int(((best>=F+10)&mask).sum()),
            near50=int(((N>=50)&mask).sum()),near80=int(((N>=80)&mask).sum()),
            levels={k:float(v[mask].mean()) for k,v in levels.items()},
            contribution={k:interval(v*mask,label) for k,v in delta.items()})
    for k,v in delta.items():
        assert abs(sum(groups[m]['contribution'][k][0] for m in list(masks)[1:5])-v.mean())<1.e-10
    assert groups['common_four']['n']-groups['common_four']['above50']==groups['all_below_50']['n']
    classes={n:dict(n=int((label==i).sum()),hard=int(((label==i)&(peak<50)).sum()),
             extra=float((u-peak)[label==i].mean()),extra_hard=float(((u-peak)*(peak<50))[label==i].mean()),
             extra_fp=float((all50-F)[label==i].mean())) for i,n in enumerate(names)}
    return dict(oracle=oracle,groups=groups,classes=classes)


@t.inference_mode()
def run(j):
    start=time.monotonic()
    _,H,_,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    src='matched'+j+'.npy'
    sha[src]=verified((src,'matched_encode'))
    u=t.as_tensor(np.load(src),device=T.device)
    x=V.cuda()
    ix=((x[:,1:]*x[:,:1]).sum(2)).argmax(1)
    near=x[t.arange(len(x),device=T.device),ix+1]
    S={k:H.new_empty(len(x),len(H),dtype=t.float64 if k.startswith('p376') else t.float32) for k in KEYS}
    for i in range(0,len(x),384):
        z=slice(i,i+384)
        f,q=family(u[z],T)
        for k in ('raw','four'):
            S['fp_'+k][z]=f[k]@H.T
            S['p376_'+k][z]=q[k]@P.T
        S['near'][z]=near[z]@H.T
    del P
    print(j,'fixed',flush=True)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    label=Y.cpu().numpy()
    rows,ranks={},{}
    for k,v in S.items():
        parts=[measure(s[:,pi],L,z,True) for s,z in zip(v.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
    del S
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    old='matched_grade_'+j+'.json'
    sha[old]=verified((old,'matched_grade'))
    prev=json.loads(Path(old).read_bytes())
    err=max(float(abs(np.subtract(means[k],prev['metrics'][k])).max()) for k in KEYS[:-1])
    assert err<1.e-7
    patch,raw=patch_ap(j,x,H,L,Y,pi)
    zn='fp_reflection_'+j+'.json'
    sha[zn]=verified((zn,'fp_reflection'))
    a=json.loads(Path(zn).read_bytes())
    nearerr=float(abs(patch.gather(1,ix[:,None]).flatten().cpu().numpy()-maps['near'][:,0]).mean())
    print(j,'near replay',nearerr,flush=True)
    assert nearerr<.001
    out=explain(j,patch.cpu().numpy(),maps,names,label)
    extra=out['oracle']['fp_or_best'][0]-a['diagnostics']['dir_plus'][0]
    assert abs(extra)<.0001
    for k in ('all','common','common_four','all_below_50'):
        g=out['groups'][k]
        print(j,k,g['n'],g['above50'],g['above80'],
              {b:round(g['contribution'][b][0],3) for b in ('patch_vs_fp','extra_vs_peak','patch_vs_c','near_vs_fp')},flush=True)
    check=dict(near_mae=nearerr,base_max=err,patch_kd=raw,fp_patch_diff=extra,
             pixel_matched=max(prev['check']['max_abs'].values()),pixel_reflection=max(a['check']['max_abs'].values()))
    kd=replay(j,rows,ranks,L,Y)
    save('fp_complement',j,dict(**out,metrics=means,kd=kd,check=check,inputs=sha,
         seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')

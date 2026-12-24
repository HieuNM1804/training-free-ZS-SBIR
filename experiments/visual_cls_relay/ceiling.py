"""Post-evaluation diagnostic only. AP upper bounds for whole-ranking selection, not retrieval."""
from report import *
meta,z=load();b=Bootstrap(z['class_ids']);a=z['ap_all'].astype(float)*100
ref=a[:,2];t={}
for key,idx in [('QM_Qproj',[6,2]),('plus_FP',[6,2,1]),('including_ablation_controls',list(range(len(MODES))))]:
    upper=a[:,idx].max(1);d=upper-ref
    assert np.all(d>=0)
    t[key]=dict(allowed=[MODES[i] for i in idx],ceiling=b.ci(b.total(upper)),headroom=b.ci(b.total(d)),deficit=b.ci(b.total(100-upper)))
    print(key,t[key])
for key in ['QM-FP','Qproj-FP','QM-Qproj']:
    u,v=[MODES.index(x) for x in key.split('-')]
    out={};t[key]=out
    for k in ['ap1_100','ap101_200','ap201_1000','ap1001_end']:
        g=100*z[k].astype(float);out[k]=b.ci(b.total(g[:,u]-g[:,v]))
    assert abs(sum(y['mean'] for y in out.values())-(a[:,u]-a[:,v]).mean())<1e-5
    print(key,[(k,round(y['mean'],5),np.round(y['ci95'],5).tolist()) for k,y in out.items()])
for name,mask in [('both_hurt',(ref<a[:,1])&(a[:,6]<a[:,1])),('QM_only',(ref<a[:,1])&(a[:,6]>a[:,1])),('Qproj_only',(ref>a[:,1])&(a[:,6]<a[:,1]))]:
    t[name]=dict(n=int(mask.sum()),FP=b.ci(b.total(mask*(100-a[:,1]))),Qproj=b.ci(b.total(mask*(100-ref))),QM=b.ci(b.total(mask*(100-a[:,6]))))
    print(name,t[name]['n'],[round(t[name][k]['mean'],5) for k in ['FP','Qproj','QM']])
write('ceiling.json',t)

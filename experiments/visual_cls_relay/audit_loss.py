"""Audit AP attribution and the three-way bound on saved KD signs without new inference."""
from report import *
from itertools import product
# Enumerate all 256 subsets of possible binary order patterns for a toy ledger.
for keep in product(range(2),repeat=8):
    e=np.asarray(list(product(range(2),repeat=3)),int)[np.array(keep,bool)]
    f,q,m=e.T
    A=((f==1)&(q==0)).sum();a=((f==0)&(q==1)).sum()
    B=((f==1)&(m==0)).sum();b=((f==0)&(m==1)).sum()
    j=(A+a+B+b-(q!=m).sum())//2
    true=(f*q*m).sum()
    assert f.sum()-A-B+max(0,j-min(a,b))<=true<=f.sum()-A-B+min(A,B,j)
meta,z=load();bs=Bootstrap(z['class_ids']);out={};ap=z['ap_all'].astype(float)*100
for key,mask in [('cut_hurts_mix_helps',(ap[:,7]<ap[:,1])&(ap[:,6]>ap[:,1])),('mix_hurts_cut_helps',(ap[:,7]>ap[:,1])&(ap[:,6]<ap[:,1])),('opposite_qproj',(ap[:,2]-ap[:,1])*(ap[:,6]-ap[:,1])<0),('opposite_equal',(ap[:,14]-ap[:,1])*(ap[:,6]-ap[:,1])<0),('both_harm',(ap[:,2]<ap[:,1])&(ap[:,6]<ap[:,1])),('both_help',(ap[:,2]>ap[:,1])&(ap[:,6]>ap[:,1]))]:
    assert mask.sum()==read(D/'signs.json')[key]['n']
for name,j in [('QM',112),('Qproj',110)]:
    if j==112:w=z['loss'].astype(float)
    else:
        w=np.empty_like(z['loss'],dtype=float)
        for i in (0,1):
            for pt in (D.parent/'P110'/'segments'/str(i)).glob('*.json'):
                d=read(pt);f=pt.with_suffix('.npz');assert sha(f.read_bytes())==d['sha']
                with np.load(f) as h:w[2*d['start']+i:2*d['stop']+i:2]=h['loss']
        name='Both'
    sel=6 if j==112 else 4
    np.testing.assert_allclose(w.sum((1,2))*100,100-ap[:,sel],atol=.0001,rtol=0)
    out[name]={k:bs.ci(bs.total(x*100)) for k,x in [('shared_FP',w[:,:,0].sum(1)),('after_1000_shared_FP',w[:,2,0]),('new',w[:,:,2].sum(1)),('ties',w[:,:,[1,3]].sum((1,2)))]}
    print(name,out[name])
write('loss_audit.json',out)

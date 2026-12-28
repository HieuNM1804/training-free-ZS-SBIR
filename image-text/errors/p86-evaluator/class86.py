"""Ext-1 post-hoc class accounting. Never imported by a retriever."""
import sys,csv
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parents[2]/'.method-worktrees/shared-prompt-error/docs/results/one-sketch'
sys.path.insert(0,str(H))
from report86 import validate

def rows(z):
    y,modes=z['class_ids'],z['modes']
    for label,name in enumerate(z['classes']):
        a=y==label; n=int(a.sum()); assert n
        ap=z['ap_all'][a].astype(float);hits=z['hits200'][a].astype(int)
        loss=z['loss'][a].mean(0)*100;tail=loss[1:].sum(0)
        np.testing.assert_allclose(loss.sum(),100-100*ap[:,1].mean(),atol=.0001)
        j=z['joint'][a].sum((0,1));assert j.shape==(3,3)
        fixes,breaks,_,_,enter,leave,*_=z['pair_changes'][a,0].sum(0)
        assert enter-leave==(hits[:,1]-hits[:,0]).sum()
        assert 0<=fixes-j[0,2]<=j[1].sum()+j[:,1].sum()-j[1,1]
        assert 0<=breaks-j[2,0]<=j[1].sum()+j[:,1].sum()-j[1,1]
        row=dict(label=name,n=n,strict_shared=j[0,0],strict_fixed=j[0,2],
                 strict_broken=j[2,0],strict_correct=j[2,2],
                 tied_either=j[1].sum()+j[:,1].sum()-j[1,1],
                 KD_fixed=fixes,KD_broken=breaks,enter_Z=enter,leave_Z=leave,
                 shared_loss_pp=loss[:,0].sum(),tail_loss_pp=tail.sum(),
                 tail_shared_pp=tail[0],tail_clip_tie_pp=tail[1],
                 tail_Z_only_pp=tail[2],tail_Z_tie_pp=tail[3],
                 tail_shared_fraction=tail[0]/tail.sum() if tail.sum() else None)
        row.update({f'AP_{mode}':ap[:,i].mean()*100 for i,mode in enumerate(modes)})
        row.update({f'hits200_{mode}':hits[:,i].mean() for i,mode in enumerate(modes)})
        yield row

if __name__=='__main__':
    records=list(rows(validate()));assert len(records)==25
    with (H/'class86.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    print('classes >50%',sum((r['tail_shared_fraction'] or 0)>.5 for r in records))

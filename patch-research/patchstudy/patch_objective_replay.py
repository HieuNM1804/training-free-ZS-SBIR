"""Recheck the Ext-2 patch tie ordering against the archived, full-width reduction."""
import patch_objective as original
from patch_objective import *
from direct_core import init
from fp_reflect_encode import Readouts,load
from routing_cutoff import audit
from pathlib import Path
import json

diffs=[]


def verify_aps(j,x,H,L,Y):
    values,checks=evaluate(j,x,H,L,Y)
    old=values[:,:,1]
    a,kd=audit(x,H,L,Y)
    ref=a[:,:,int(j)-1]
    err=abs(old*100-ref)
    before=old.argmax(1)
    after=ref.argmax(1)
    change=before!=after
    rows=t.arange(len(x),device=x.device)
    regret=ref[rows,after]-ref[rows,before]
    assert err.max()<1.e-10 and regret.max()<1.e-10
    # Isolate reduction layout from the placement of the constant 100.
    scaled=(old*100).argmax(1)
    item=dict(old_vs_times100=int((before!=scaled).sum()),times100_vs_reference=int((scaled!=after).sum()),
              changed=int(change.sum()),max_difference=float(err.max()),max_regret=float(regret.max()),kd=kd)
    print('reference AP',item,flush=True)
    diffs.append(item)
    values[:,:,1]=ref
    return values,checks


def checked_record(tag,j,*args,**kw):
    assert len(diffs)==2 and j=='2'
    record('patch_objective_replay',j,*args,**kw,tie_audit=diffs)


if __name__=='__main__':
    init()
    import cv2
    cv2.setNumThreads(1)
    original.evaluate=verify_aps
    original.record=checked_record
    with t.inference_mode():run('2',Readouts(load()))
    print('DONE')

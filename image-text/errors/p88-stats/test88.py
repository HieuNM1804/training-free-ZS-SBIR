"""Synthetic checks, including the actual evaluator's tie filters."""
import json
import sys
import numpy as np
import p88 as p
sys.path.insert(0,str(p.SOURCE))
from experiments.one_sketch import diagnostics as d


def row(score):
    pred = np.array(score,dtype=np.float32)
    rel = np.arange(pred.shape[1])==0
    order = np.argsort(-pred,kind='stable')
    info,changes,_ = d.analyze(pred,order,order,rel)
    joint, loss, tail = d.ledger(pred,order,order,rel)
    exchange,stats = d.experiment88(pred,order,rel)
    return dict(joint=joint,loss=loss,tail=tail,exchange=exchange,stats=stats,
                pair_changes=changes,**dict(zip(d.FIELDS,np.column_stack([
                info[:,3:].sum(1),np.zeros(len(info)),info[:,3:].sum(1),info]).T)))


def case(c,s,x,zsync,zcross):
    vals = [c,1,s,x,1,zsync,zcross,1,1,1]
    return row([[v,2,0] for v in vals])


a = case(1,3,1,3,1)
b = case(1,2,1,3,1)
c = case(3,3,3,1,3)
d0 = case(2,3,1,3,1)
e = row([[1,1,2,2,0]]*10)
assert e['exchange'][0].sum()==0 and e['exchange'][1].sum()==1
assert e['joint'][:,1,1].sum()==1
rows = [a,b,c,d0,e,a,c]
z = {k:np.stack([q[k] for q in rows]) for k in a}
z.update(modes=np.array(d.MODES),classes=np.array(['A','B']),class_ids=np.array([0]*5+[1]*2),
         pairs=np.array(d.PAIRS),pair_fields=np.array(d.PAIR_FIELDS))
r=p.summarize(z)
json.dumps(r,allow_nan=False)
assert r['locked']['reject'] is False
assert np.isclose(r['locked']['advantage_joint_win_pp']['estimate'],100*(2/3+1))
assert np.allclose(r['locked']['advantage_joint_win_pp']['ci95'],[150,200])
assert r['exchange']['Closs_Zloss']['all']['counts']['S_Ctie_Zwin']==1
assert r['exchange']['Ctie_Zloss']['all']['counts']['n']==1
assert r['exchange']['Closs_Zloss']['1001_end']['estimates']['Csync-Ccross']['ci95'] is None
assert r['locked']['advantage_joint_win_pp']['omit_class']=={'A':200,'B':150}
print('PASS synthetic P88')

f = row([[1,2,0]]*2+[[-1,2,0],[1,2,0],[1,2,0],[-1,2,0],[1,2,0]]+[[1,2,0]]*3)
for k in f:
    z[k][4] = f[k]
r2 = p.summarize(z)
assert r2['locked']['damage_pp']['estimate']>0 and r2['locked']['reject'] is True
print('PASS strict shared damage')

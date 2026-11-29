"""Canonical paired evaluation for the low-novelty SITH adaptation."""
import sys,json,hashlib
from pathlib import Path
import torch
P=Path('/kaggle/working/clip-rank');O=P/'sith-query-task-control'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import evaluate,summary

def finish(split,indices,ql,gl,q,g,t,u,features,gates,checks):
    gallery=(100*g@u.T).softmax(1)
    base=evaluate((100*q@t.T).softmax(2).mean(1),gallery,ql,gl,split)
    native=torch.cat(features['native']);identity=torch.cat(features['identity'])
    error=(native-identity).abs().max().item();assert error==0,error
    gate=torch.cat(gates)
    report={'split':split,'queries':len(indices),'gallery':len(g),'baseline':summary(*base),'conditions':{},'checks':checks,'identity_error':error,'no_gradients_or_training':True,'novelty':'low; SITH adaptation requiring further development','gate_statistics':{'minimum':gate.min().item(),'maximum':gate.max().item(),'mean':gate.mean().item(),'fraction_at_floor':(gate<=.800001).float().mean().item()}}
    rows={'indices':indices,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    for name,parts in features.items():
        z=torch.cat(parts).cuda();ap,pr=evaluate((100*z@t.T).softmax(2).mean(1),gallery,ql,gl,split)
        report['conditions'][name]=summary(ap,pr,base[0]);rows[name+'_ap']=ap;rows[name+'_p']=pr
        print(name,report['conditions'][name],flush=True)
    O.mkdir(exist_ok=True);f=O/(split+'.pt');torch.save(rows,f)
    report['evidence_sha256']=hashlib.sha256(f.read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))

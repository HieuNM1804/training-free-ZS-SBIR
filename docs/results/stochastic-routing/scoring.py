"""Canonical paired AP, stochastic means and explicitly labelled oracles."""
import json,time,hashlib
from pathlib import Path
import torch
from torch.nn.functional import normalize
from data import evaluate,summary
O=Path('/kaggle/working/clip-rank/stochastic-routing-control')

@torch.inference_mode()
def finish(split,ix,ql,gl,q,g,t,u,native,features,checks):
    begin=time.time();gallery=(100*g@u.T).softmax(1)
    base=evaluate((100*q.cuda()@t.T).softmax(2).mean(1),gallery,ql,gl,split)
    z=features.cuda();prob=(100*z@t.T).softmax(-1).mean(2)
    algebra=(prob[:3].mean(1)@gallery[:17].T-(prob[:3]@gallery[:17].T).mean(1)).abs().max().item()
    assert algebra<1e-6,algebra
    checks.update(score_average_error=algebra,native_cache_max_error=(native-q).abs().max().item())
    settings={'native':(100*native.cuda()@t.T).softmax(-1).mean(1)}
    for n in (1,4,16):settings['mean_posterior_'+str(n)]=prob[:,:n].mean(1)
    settings['mean_embedding_16']=(100*normalize(z.mean(1),dim=-1)@t.T).softmax(-1).mean(1)
    for j in range(16):settings['draw_'+str(j)]=prob[:,j]
    rows={'indices':ix,'labels':ql,'baseline_ap':base[0],'baseline_p':base[1]}
    report=dict(split=split,queries=len(ix),gallery=len(g),seed=42,dropout=.2,draws=16,baseline=summary(*base),conditions={},checks=checks,novelty='low; forward-only uCLIP adaptation',no_gradients_or_training=True)
    for name,p in settings.items():
        ap,pr=evaluate(p,gallery,ql,gl,split)
        rows[name+'_ap']=ap.cpu();rows[name+'_p']=pr.cpu()
        report['conditions'][name]=summary(ap,pr,base[0]);print(name,report['conditions'][name],flush=True)
    aps=torch.stack([rows['draw_'+str(j)+'_ap'] for j in range(16)])
    prs=torch.stack([rows['draw_'+str(j)+'_p'] for j in range(16)])
    choice=aps.argmax(0);oracle=aps.max(0).values;op=prs.gather(0,choice[None]).squeeze(0)
    report['label_assisted_oracle_draws_only']=summary(oracle,op,base[0])
    report['label_assisted_oracle_including_native_mAP']=100*torch.maximum(oracle,rows['native_ap']).mean().item()
    rows['oracle_draw_ap']=oracle;rows['oracle_draw_p']=op;rows['oracle_draw_choice']=choice
    report['seconds_evaluation']=time.time()-begin
    torch.save(rows,O/(split+'.pt'))
    torch.save({'features':features,'native':native,'indices':ix},O/(split+'-features.pt'))
    report['evidence_sha256']=hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))


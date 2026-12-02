"""Record the complete factorial; effects are diagnostic, not new configurations."""
from pathlib import Path
import json,torch
O=Path('/kaggle/working/clip-rank/text-route-mediation-v1')

def record(split,ap,rows,supports,old):
    native=ap['support0_weights0'];changed=ap['support1_weights1']
    errors=dict(native=float((native-old['results']['native']['ap']).abs().max()),
        changed=float((changed-old['results']['no_template_value']['ap']).abs().max()))
    assert max(errors.values())<1e-6,errors
    a=ap['support1_weights0']-native;b=ap['support0_weights1']-native
    interaction=changed-ap['support1_weights0']-ap['support0_weights1']+native
    effect_support=.5*((ap['support1_weights0']-native)+(changed-ap['support0_weights1']))
    effect_weight=.5*((ap['support0_weights1']-native)+(changed-ap['support1_weights0']))
    effects={k:dict(mean=float(v.mean()),paired_se=float(v.std()/1024**.5)) for k,v in dict(support_average=effect_support,weight_average=effect_weight,interaction=interaction,support_at_native=a,weights_at_native=b).items()}
    s0,s1=[s.cpu() for s in supports]
    overlap=(s0[:,:,None]==s1[:,None,:]).any(-1).sum(-1)
    roles=torch.load(O.parent/'concept-roles-v1'/(split+'-evidence.pt'),weights_only=True)
    assert old['paths']==roles['paths']
    truth=roles['truth'];covered=truth>=0
    oldhit=s0[covered,0]==truth[covered];newhit=s1[covered,0]==truth[covered]
    result=dict(split=split,queries=1024,full_benchmark=False,diagnostic_only=True,parent_group='text-route-v1',
        results=rows,effects=effects,reference_errors=errors,
        support=dict(top1_changed=int((s0[:,0]!=s1[:,0]).sum()),mean_top8_overlap=float(overlap.float().mean()),
            covered_top1_recovered=int((newhit&~oldhit).sum()),covered_top1_lost=int((oldhit&~newhit).sum())),
        interpretation='Factorial effects use repeated diagnostic queries. No inference configuration is selected from these cells.')
    (O/(split+'.json')).write_text(json.dumps(result,indent=2))
    torch.save(dict(ap=ap,indices=old['indices'],paths=old['paths']),O/(split+'-evidence.pt'))
    print('MEDIATION',json.dumps(result),flush=True)

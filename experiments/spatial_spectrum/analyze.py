"""Describe all stages without choosing a retrieval intervention."""
from pathlib import Path
import json,torch
P=Path('/kaggle/working/clip-rank');O=P/'spatial-spectrum-v1'


def correlations(x,ap,labels):
    def corr(a,b):
        a=a-a.mean(0);b=b-b.mean(0)
        return (a*b).sum(0)/(a.square().sum(0)*b.square().sum(0)).sqrt().clamp_min(1e-30)
    y=ap.double()[:,None,None].expand_as(x)
    xc=x.clone();yc=y.clone()
    for c in labels.unique():
        mask=labels==c;xc[mask]-=xc[mask].mean(0);yc[mask]-=yc[mask].mean(0)
    return dict(marginal=corr(x,y).tolist(),within_class=corr(xc,yc).tolist())


def main():
    results=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        roles={role:torch.load(O/(split+'-'+role+'.pt'),weights_only=True) for role in ['sketch','photo']}
        prior=torch.load(P/'mlp-gate-v1'/(split+'-evidence.pt'),weights_only=True)
        assert prior['paths']==roles['sketch']['paths']
        names=sorted({Path(p).parent.name for p in prior['paths']})
        labels=torch.tensor([names.index(Path(p).parent.name) for p in prior['paths']])
        result=dict(split=split,samples_per_modality=1024,diagnostic_only=True,full_benchmark=False,names=roles['sketch']['names'],roles={})
        for role,data in roles.items():
            stages={}
            for stage,values in data['values'].items():
                row=dict(mean=values.mean(0).tolist(),std=values.std(0).tolist(),white=data['white'][stage].tolist())
                if role=='sketch':row['ap_correlation']=correlations(values,prior['results']['native']['ap'],labels)
                stages[stage]=row
            v=data['values']['residual'];start,end=v[:,0],v[:,-1]
            summary=dict(mean_ac_growth=float((end[:,1]/start[:,1]).mean()),mean_dc_growth=float((end[:,0]/start[:,0]).mean()),fraction_non_dc_ratio_declines=float((end[:,2]<start[:,2]).double().mean()),fraction_ac_rms_increases=float((end[:,1]>start[:,1]).double().mean()),mean_initial_non_dc=float(start[:,2].mean()),mean_final_non_dc=float(end[:,2].mean()))
            result['roles'][role]=dict(stages=stages,residual_summary=summary)
            print('SPECTRUM',split,role,json.dumps(summary),flush=True)
        (O/(split+'-analysis.json')).write_text(json.dumps(result,indent=2));results.append(result)
    (O/'summary.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':main()

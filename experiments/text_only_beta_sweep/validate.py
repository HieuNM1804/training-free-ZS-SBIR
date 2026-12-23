"""Independent text-only reconstruction on Kaggle CPU; no benchmark tuning."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util,json,torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');O=P/'text-only-beta-sweep-v1'
B=P/'baseline-k8-sum-branch/package'

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    spec=importlib.util.spec_from_file_location('text_only_run',O/'run.py')
    run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)
    constants=torch.load(B/'constants.pt',map_location='cpu',weights_only=True)
    model=SimpleNamespace(**{n:v.double() for n,v in constants.items() if not n.startswith('rotation_')})
    # Transform the fixed text bank once, before seeing any sketch.
    output_text=((model.target@model.output_basis)*model.output_scale)@model.output_basis.T
    rows=[]
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        s=torch.load(P/'layer-evidence-v1'/(split+'-sketch.pt'),map_location='cpu',weights_only=True)['native'][:17]
        source=normalize(s.double(),dim=-1)
        for axes in [model.domain,model.common]:
            source=normalize(source-source@axes@axes.T,dim=-1)
        source=normalize((source@model.input_basis)*model.input_scale,dim=-1)
        for index in range(20):
            k=8;beta=2.+98.*index/19
            values,ids=(source@model.atoms.T).topk(k,dim=-1)
            weights=(beta*values).softmax(-1)
            expected=normalize(torch.einsum('nk,nkd->nd',weights,output_text[ids]),dim=-1).float()
            actual=run.query(model,s,k,beta)
            error=float((actual-expected).abs().max())
            assert error<1e-6,(split,k,error)
            rows.append(dict(split=split,k=k,beta=beta,text_bank_reconstruction_error=error))
    result=dict(transport_attributes_absent=not hasattr(model,'rotation_left') and not hasattr(model,'rotation_right'),
        independent_fixed_text_bank_reconstruction=True,checks=rows)
    (O/'validation.json').write_text(json.dumps(result,indent=2))
    print('TEXT_ONLY_VALIDATED',max(r['text_bank_reconstruction_error'] for r in rows))

if __name__=='__main__':main()

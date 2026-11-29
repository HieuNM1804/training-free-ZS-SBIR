"""Fix lexical heads before any SBIR scores are observed."""
from common import *
import random

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();changes={};ids=None
    for part in (0,1):
        data=torch.load(O/('calibration-'+str(part)+'.pt'),weights_only=True)
        if ids is not None:assert torch.equal(ids,data['indices'])
        ids=data['indices'];changes.update(data['changes'])
    assert len(changes)==144
    scores={k:float((v[:64]-v[64:]).mean()) for k,v in changes.items()}
    order=sorted(scores,key=lambda k:(-scores[k],k))
    selected=[list(map(int,k.split('_'))) for k in order[:4]]
    rng=random.Random(42);control=[]
    for layer in sorted({x[0] for x in selected}):
        n=sum(x[0]==layer for x in selected)
        available=[h for h in range(12) if [layer,h] not in selected]
        control.extend([[layer,h] for h in rng.sample(available,n)])
    result=dict(selected=selected,control=control,scores=scores,identification_word_indices=ids.tolist(),seed=42,head_count=4,uses_benchmark_labels=False)
    path=O/'selection.json';path.write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(selected=selected,control=control,selected_scores=[scores[k] for k in order[:4]],selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))

if __name__=='__main__':main()

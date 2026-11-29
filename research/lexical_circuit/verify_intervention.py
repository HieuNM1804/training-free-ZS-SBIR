"""Independent frozen-model identity and query independence checks."""
from common import *
from intervention import HeadAblation

@torch.inference_mode()
def verify_intervention(selection):
    m=model();before=digest(m)
    classes=json.loads((P/'sketchy/classes.json').read_text())['sketchy_1']
    paths,_,_=load('sketch',classes);dataset=Images(paths[:3])
    x=torch.stack([dataset[i] for i in range(3)]).cuda()
    native=normalize(m.encode_image(x),dim=-1)
    op=HeadAblation(m);op.set()
    empty=normalize(m.encode_image(x),dim=-1)
    error=(native-empty).abs().max().item();assert error==0,error
    op.set(selection['selected']);active=normalize(m.encode_image(x),dim=-1)
    order=[2,0,1];reordered=normalize(m.encode_image(x[order]),dim=-1)
    singleton=normalize(m.encode_image(x[1:2]),dim=-1)
    pe=(active[order]-reordered).abs().max().item()
    se=(active[1:2]-singleton).abs().max().item();assert max(pe,se)<1e-5
    result=dict(empty_intervention_max_error=error,permutation_max_error=pe,singleton_max_error=se,direct_attention_max_error=op.max_error,parameter_sha256=before)
    op.close();check_frozen(m,before)
    result['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result

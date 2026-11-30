from pathlib import Path
import sys,json,time,hashlib
import torch
P=Path('/kaggle/working/clip-rank');O=P/'public-vocabulary-control'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'two-mechanism-feasibility'),str(P/'semantic-vocabulary-bottleneck')]
import data
from evaluation import score

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    while not all((O/(r+'-encode.json')).exists() for r in ('drawing','photo')):time.sleep(3)
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    reference=json.loads((P/'semantic-vocabulary-bottleneck'/(split+'.json')).read_text())['selected_paths']
    lookup={n:i for i,n in enumerate(paths)};selected=torch.tensor([lookup[n] for n in reference])
    q=q[selected].cuda();ql=ql[selected];g=g.cuda()
    native={r:torch.load(P/(r+'.pt'),weights_only=True).cuda() for r in ('drawing','photo')}
    words=json.loads((P/'words.json').read_text());banks={'baseline':native,'public':{},'union':{}}
    for role in ('drawing','photo'):
        b=torch.load(O/(role+'-bank.pt'),weights_only=True)
        additional=[i for i,w in enumerate(b['words']) if w not in set(words)]
        banks['public'][role]=b['bank'].cuda()
        banks['union'][role]=torch.cat((native[role],b['bank'][additional].cuda()))
    ids=torch.load(P/'two-mechanism-feasibility'/(split+'-banks.pt'),weights_only=True)['neighbors'].cuda()
    reports,saved,checks=score(q,g,ql,gl,banks,ids,split)
    torch.save(dict(**saved,selected=selected,query_labels=ql,gallery_labels=gl),O/(split+'.pt'))
    out=dict(split=split,reports=reports,verification=checks,selected_paths=reference,
        vocabulary_sizes={n:len(x['drawing']) for n,x in banks.items()},seconds=time.time()-start,
        gradients=False,training=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        construction='fixed public catalogue; no target-name selection',novelty='low')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)

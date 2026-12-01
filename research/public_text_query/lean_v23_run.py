"""Full benchmark replay and complete query-independence audit on Kaggle."""
from pathlib import Path
import sys,json,time,hashlib,subprocess,torch
from build_public_method import build_public_method
from text_encoder import FrozenTextEncoder,digest
from export_index import export_index
from lean_index import LeanPublicIndex
from lean_audit import audit_scores
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-lean-index-v23'
sys.path.insert(0,str(P/'contour-occupancy'));import data

@torch.inference_mode()
def run(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del classes
    q=q[:,0].cuda();g=g.cuda()
    db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True)
    pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
    assert db['words']==pb['words']
    settings=json.loads((O/'best_settings.json').read_text())[split]
    encoder=FrozenTextEncoder()
    original=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),encoder,
        settings['method'],settings['vocabulary']['mode'],settings['vocabulary']['partition_mode'])
    artifact_path=O/(split+'-index.pt')
    torch.save(export_index(original),artifact_path)
    lean=LeanPublicIndex.load(artifact_path)
    checks=audit_scores(original,lean,q,O/(split+'-progress.json'))
    ap,pr,metric=evaluate(q,g,ql,gl,split,lambda a,b:lean.score(a),data._retrieval_metrics)
    reference=torch.load(P/'public-release-replay-v23'/(split+'.pt'),weights_only=True)
    assert torch.equal(ap,reference['ap']) and torch.equal(pr,reference['precision'])
    torch.save({'ap':ap,'precision':pr},O/(split+'.pt'))
    fixture=O/(split+'-fixture.pt')
    torch.save({'query':q[:17].cpu(),'scores':original.score(q[:17]).cpu()},fixture)
    probe=subprocess.run([sys.executable,str(O/'lean_probe.py'),str(artifact_path),str(fixture)],capture_output=True,text=True)
    assert probe.returncode==0,probe.stderr
    independent=json.loads(probe.stdout)
    report=finish_report(split,q,g,lean,encoder,artifact_path,checks,metric,independent,ap)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    print('COMPLETE',report,flush=True)

@torch.inference_mode()
def finish_report(split,q,g,lean,encoder,artifact_path,checks,metric,independent,ap):
    timings={}
    for count in [1,128]:
        for _ in range(3):lean.score(q[:count])
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(50):lean.score(q[:count])
        torch.cuda.synchronize();timings[str(count)]=(time.perf_counter()-start)*1000/50
    encoder.verify()
    h=hashlib.sha256()
    with artifact_path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):h.update(block)
    return {'split':split,'queries':len(q),'gallery':len(g),'mAP':float(ap.mean()*100),
            'reference_ap_max_error':0.,'reference_precision_max_error':0.,
            'score_audit':checks,'fresh_process':independent,'metric_checks':metric,
            'scoring_ms_excluding_encoding_and_sort':timings,
            'index_bytes':artifact_path.stat().st_size,'index_sha256':h.hexdigest(),
            'parameter_hash':digest(encoder.model),'gradients_used':False,
            'training':False,'target_labels_in_index':False}

if __name__=='__main__':
    for split in sys.argv[1:]:run(split)

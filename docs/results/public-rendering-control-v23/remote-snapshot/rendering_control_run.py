from pathlib import Path
import sys,json,torch
from build_public_method import build_public_method,parse_configuration
from text_encoder import FrozenTextEncoder,digest
from rendering_sentence import build_rendering_sentence
TEMPLATES=['a line drawing of a {}.','a black line drawing of a {}.','a line drawing of a {} on a white background.','a black line drawing of a {} on a white background.','a white line drawing of a {} on a black background.','a black line drawing of a {} on a blank background.','a black line drawing of a {} on a plain background.']
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-rendering-control-v23'
sys.path.insert(0,str(P/'contour-occupancy'));import data

@torch.inference_mode()
def run(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    ec=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',ec);_,gl,g=data.load('photo',ec);del ec
    q=q[:,0].cuda();g=g.cuda();encoder=FrozenTextEncoder()
    db=torch.load(P/'public-text-query/drawing-bank.pt',weights_only=True)
    pb=torch.load(P/'public-text-query/photo-bank.pt',weights_only=True)
    assert db['words']==pb['words']
    settings=json.loads((O/'best_settings.json').read_text())[split]
    config=parse_configuration(settings['method'])
    base=build_public_method(g,db['words'],db['bank'].cuda(),pb['bank'].cuda(),encoder,
          settings['method'],settings['vocabulary']['mode'],settings['vocabulary']['partition_mode'])
    reports={};assets={};saved={}
    for mode in ['baseline']+['prompt'+str(i) for i in range(len(TEMPLATES))]:
        if mode=='baseline':method=base;meta=base.metadata
        else:method,meta=build_rendering_sentence(base,g,encoder,config,TEMPLATES[int(mode[6:])])
        rows=torch.linspace(0,len(q)-1,64).long().cuda();sample=q[rows]
        scores=method.score(sample)
        assert torch.equal(scores,torch.cat([method.score(sample[i:i+1]) for i in range(len(sample))]))
        assert torch.equal(scores,method.score(sample.flip(0)).flip(0))
        ap,pr,check=evaluate(q,g,ql,gl,split,lambda a,b:method.score(a),data._retrieval_metrics)
        saved[mode+'_ap']=ap;saved[mode+'_precision']=pr;assets[mode]=meta
        if mode=='baseline':
            ref=torch.load(P/'public-release-replay-v23'/(split+'.pt'),weights_only=True)['ap']
            assert torch.equal(ap,ref)
        reports[mode]={'mAP':float(ap.mean()*100),'precision':float(pr.mean()*100),
          'singleton_error':0.,'query_order_error':0.,'independence_queries':64,**check}
        print(split,mode,reports[mode],flush=True)
        (O/(split+'-progress.json')).write_text(json.dumps(reports))
    encoder.verify();torch.save(saved,O/(split+'.pt'))
    (O/(split+'-assets.json')).write_text(json.dumps(assets))
    (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),
      'reports':reports,'target_labels_in_inference':False,'parameter_hash':digest(encoder.model)},indent=2))
if __name__=='__main__':
    for split in sys.argv[1:]:run(split)

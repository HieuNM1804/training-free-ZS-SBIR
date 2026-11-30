from pathlib import Path
import hashlib,json,sys,zipfile
import torch
from torch.nn.functional import one_hot
P=Path('/kaggle/working/clip-rank');O=P/'zero-target-control'
sys.path.insert(0,str(O))
from voting import Voter

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    checks={};scores={};diagnostic={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        report=json.loads((O/(split+'.json')).read_text());saved=torch.load(O/(split+'.pt'),weights_only=True)
        raw=torch.load(O/(split+'-features.pt'),weights_only=True)
        assert hashlib.sha256((O/(split+'-features.pt')).read_bytes()).hexdigest()==report['feature_sha256']
        assert report['parameter_hash_before']==report['parameter_hash_after']=='0a3e740da052f17eecc5516b852a053d5debb58d34b2b3ad95015d836c36bfa0'
        assert torch.equal(raw['selected'],saved['selected'])
        db=torch.load(P/'target-vocabulary-full'/(split+'-banks.pt'),weights_only=True)['closed']['drawing'].cuda()
        voter=Voter(db);maximum=0.;summary=[];predictions=[]
        for i,f in enumerate(raw['features']):
            f=f.cuda();out,diag=voter(f);p=((f@db.T)/.01).softmax(-1)
            area=raw['crops'][i,:,2]*raw['crops'][i,:,3]
            largest=area.argsort(descending=True,stable=True)[:19]
            random=torch.randperm(64,generator=torch.Generator().manual_seed(137+i))[:19]
            out['largest_mean']=p[largest.cuda()].mean(0);out['random_mean']=p[random.cuda()].mean(0)
            out['zero_hard']=one_hot(out['zero'].argmax(),len(db)).float()
            for name,value in out.items():
                if name=='remaining_mean':continue
                error=float((value.cpu()-saved['outputs'][name][i]).abs().max());maximum=max(maximum,error)
            assert torch.equal(diag['order'],raw['diagnostics'][i]['order'])
            selected=diag['order'][:19];truth=int(saved['query_labels'][i]);prediction=diag['predictions'];predictions.append(prediction)
            summary.append({'native_correct':int(saved['outputs']['baseline'][i].argmax())==truth,
                            'true_class_present_any_view':bool((prediction==truth).any()),
                            'true_class_present_selected':bool((prediction[selected]==truth).any()),
                            'true_view_fraction':float((prediction==truth).float().mean()),
                            'selected_true_fraction':float((prediction[selected]==truth).float().mean()),
                            'selected_mean_area':float((area[selected].float()/area[0]).mean()),
                            'largest_mean_area':float((area[largest].float()/area[0]).mean())})
        assert maximum==0.,maximum
        assert voter.events==report['fallback_events']
        for name,row in report['reports'].items():
            assert abs(float(saved[name+'_ap'].mean()*100)-row['mAP'])<2e-5
            correct=saved['outputs'][name].argmax(1)==saved['query_labels']
            native=saved['outputs']['baseline'].argmax(1)==saved['query_labels']
            assert int((correct&~native).sum())==row['class_repaired']
            assert int((~correct&native).sum())==row['class_harmed']
            assert report['checks'][name]['ap_max_error']<2e-6 and report['checks'][name]['precision_max_error']<2e-6
        profile={}
        for name,rows in [('all',summary),('native_correct',[x for x in summary if x['native_correct']]),('native_incorrect',[x for x in summary if not x['native_correct']])]:
            profile[name]={'count':len(rows),**{key:sum(float(x[key]) for x in rows)/len(rows) for key in summary[0] if key!='native_correct'}}
        checks[split]={'output_replay_max_error':maximum,'parameter_hash_unchanged':True,'metric_checks':{k:report['checks'][k] for k in report['reports']},'fallback_events':voter.events,'tied_queries':report['tied_queries']}
        scores[split]={name:row['mAP'] for name,row in report['reports'].items()};diagnostic[split]=profile
        torch.save({'selected':raw['selected'],'crops':raw['crops'],'diagnostics':raw['diagnostics'],'view_predictions':torch.stack(predictions),'query_diagnostic':summary},O/(split+'-compact-diagnostics.pt'))
    result={'splits':checks,'scores':scores,'view_diagnostics':diagnostic,'source_verified':True,'training':False,'gradients':False}
    (O/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result),flush=True)
    files=[f for f in O.iterdir() if f.is_file() and f.suffix in ['.py','.json','.pt','.log'] and not f.name.endswith('-features.pt')]
    manifest={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    (O/'evidence-manifest.json').write_text(json.dumps(manifest,indent=2));files.append(O/'evidence-manifest.json')
    archive=O/'evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in files:z.write(f,f.name)
        for f in (O/'initial-batch-evaluation').iterdir():
            if f.is_file():z.write(f,'initial-batch-evaluation/'+f.name)
    data=archive.read_bytes();print('ARCHIVE',json.dumps({'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}),flush=True)

if __name__=='__main__':main()

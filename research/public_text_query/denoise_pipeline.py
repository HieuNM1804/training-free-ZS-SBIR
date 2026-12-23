"""Seen-selected text modality removal, then one full three-split evaluation."""
from pathlib import Path
import json, os, psutil, subprocess, sys, time, traceback, shutil, hashlib
P=Path('/kaggle/working/clip-rank');S=P/'public-text-query';O=P/'denoise-seen-v1'
FAMILY='denoise'
O.mkdir(exist_ok=True)

def status(phase,**fields):
    value=dict(phase=phase,pid=os.getpid(),timestamp=time.time(),**fields)
    tmp=O/'pipeline.tmp';tmp.write_text(json.dumps(value,indent=2));tmp.replace(O/'pipeline.json')
    print(json.dumps(value),flush=True)

def execute(names,script,mode,directory):
    group=[]
    for gpu,name in enumerate(names):
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2')
        with (directory/(name+'.log')).open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',str(S/script),name,mode],cwd=S,env=env,stdout=log,stderr=subprocess.STDOUT)
        group.append(p)
    status('running',stage=script,items=names,workers=[p.pid for p in group])
    for p in group:
        if p.wait():raise RuntimeError(f'Worker {p.pid} failed')

def main(prior_pid):
    global S
    status('waiting',prior_pid=prior_pid)
    while True:
        predecessor = 'denoise-seen-v1' if FAMILY == 'contrast' else 'text-anchor-full-v1'
        if FAMILY == 'pursuit': predecessor = 'contrast-seen-v1'
        if FAMILY == 'centered': predecessor = 'pursuit-seen-v1'
        if FAMILY == 'orthogonal': predecessor = 'centered-seen-v1'
        if FAMILY == 'posterior': predecessor = 'orthogonal-seen-v1'
        if FAMILY == 'language': predecessor = 'posterior-seen-v1'
        if FAMILY == 'caption': predecessor = 'language-seen-v1'
        if FAMILY == 'gloss': predecessor = 'caption-seen-v1'
        if FAMILY == 'density': predecessor = 'gloss-seen-v1'
        if FAMILY == 'lexicon': predecessor = 'density-seen-v1'
        if FAMILY == 'joint': predecessor = 'lexicon-seen-v1'
        if FAMILY == 'spectral': predecessor = 'joint-seen-v1'
        if FAMILY == 'fusion': predecessor = 'spectral-seen-v1'
        if FAMILY == 'nonnegative': predecessor = 'fusion-seen-v1'
        if FAMILY == 'softtoken': predecessor = 'nonnegative-seen-v1'
        if FAMILY == 'target': predecessor = 'softtoken-seen-v1'
        if FAMILY == 'output': predecessor = 'depth-seen-v1'
        if FAMILY == 'targetfusion': predecessor = 'output-seen-v1'
        if FAMILY == 'refined': predecessor = 'targetfusion-seen-v1'
        if FAMILY == 'adaptive': predecessor = 'refined-seen-v1'
        if FAMILY == 'coherent': predecessor = 'adaptive-seen-v1'
        if FAMILY == 'common': predecessor = 'coherent-seen-v1'
        if FAMILY == 'commonrefined': predecessor = 'common-seen-v1'
        if FAMILY == 'commongeometry': predecessor = 'standalone-common-audit-v1'
        if FAMILY == 'synset': predecessor = 'commongeometry-seen-v1'
        if FAMILY == 'commonjoint': predecessor = 'synset-seen-v1'
        if FAMILY == 'entropy': predecessor = 'commonjoint-seen-v1'
        if FAMILY == 'localcontrast': predecessor = 'entropy-seen-v1'
        if FAMILY == 'captionwords': predecessor = 'localcontrast-seen-v1'
        if FAMILY == 'coordinates': predecessor = 'captionwords-seen-v1'
        if FAMILY == 'affine': predecessor = 'coordinates-seen-v1'
        if FAMILY == 'rotationquery': predecessor = 'affine-seen-v1'
        if FAMILY == 'frequent': predecessor = 'rotationquery-seen-v1'
        if FAMILY == 'shared': predecessor = 'frequent-seen-v1'
        if FAMILY == 'centering': predecessor = 'shared-seen-v1'
        state=json.loads((P/predecessor/'pipeline.json').read_text())
        if state['phase']=='complete':break
        if state['phase']=='failed':raise RuntimeError(state)
        if not psutil.pid_exists(prior_pid):raise RuntimeError('Prior process absent without complete artifacts')
        time.sleep(10)
    snapshot=O/('worker-source-'+str(os.getpid()));snapshot.mkdir(exist_ok=False)
    for source in S.glob('*.py'):shutil.copy2(source,snapshot/source.name)
    pins={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(snapshot.glob('*.py'))}
    (O/'worker-source.json').write_text(json.dumps(dict(path=str(snapshot),sha256=pins),indent=2))
    S=snapshot
    execute(['sketchy','tuberlin'],'anchor_seen.py',FAMILY,O)
    reports=[json.loads((O/(d+'.json')).read_text()) for d in ['sketchy','tuberlin']]
    candidates=sorted(reports[0]['reports'])
    scores={c:sum(r['reports'][c]['macro_mAP'] for r in reports)/2 for c in candidates}
    def tie_order(name):
        if FAMILY in ['language','caption','gloss','density','lexicon','joint','spectral','fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']: return (name,)
        return tuple(-int(x) for x in name.split('_')[1].split('x'))
    selected=max(candidates,key=lambda c:(scores[c],tie_order(c)))
    lock=dict(selected=selected,seen_macro_mAP=scores,unseen_metrics_used=False,training=False,
        selection='mean dataset macro mAP; lower rank breaks ties',one_configuration_for_all_splits=True)
    (O/'selection.json').write_text(json.dumps(lock,indent=2))
    out=P/('text-'+FAMILY+'-full-v1');out.mkdir(exist_ok=True)
    for splits in [['sketchy_1','sketchy_2'],['tuberlin']]:
        execute(splits,'text_top1_run.py',FAMILY,out)
    status('complete',selection=lock)

if __name__=='__main__':
    if len(sys.argv)>2:
        FAMILY=sys.argv[2]
        assert FAMILY in ['denoise','contrast','pursuit','centered','orthogonal','posterior','language','caption','gloss','density','lexicon','joint','spectral','fusion','nonnegative','softtoken','target','output','targetfusion','refined','adaptive','coherent','common','commonrefined','commongeometry','synset','commonjoint','entropy','localcontrast','captionwords','coordinates','affine','rotationquery','frequent','shared','centering']
        O=P/(FAMILY+'-seen-v1');O.mkdir(exist_ok=True)
    try:main(int(sys.argv[1]))
    except Exception:status('failed',error=traceback.format_exc());raise

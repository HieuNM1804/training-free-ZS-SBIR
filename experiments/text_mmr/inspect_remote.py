"""Read-only status inspection; never launch or restart numerical workers."""
from pathlib import Path
import json
P=Path('/kaggle/working/clip-rank');O=P/'text-mmr-fixed-v1'

def process(pid):
    directory=Path('/proc')/str(pid)
    if not directory.exists():return dict(pid=pid,exists=False,live=False)
    try:
        state=(directory/'stat').read_text().split()[2]
        command=(directory/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')
    except FileNotFoundError:return dict(pid=pid,exists=False,live=False)
    belongs_to_experiment=('text-mmr' in command)
    return dict(pid=pid,exists=True,process_state=state,live=state not in ['Z','X'] and belongs_to_experiment,command=command)

def main():
    if not O.exists():print(json.dumps(dict(status='remote_artifacts_missing',directory=str(O))));return
    path=O/'pipeline.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    processes=[process(pid) for pid in [state.get('pid'),*state.get('workers',{}).values()] if pid]
    results={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        path=O/(split+'.json')
        if path.exists():results[split]=json.loads(path.read_text())
    report=dict(pipeline=state,processes=processes,completed_splits=list(results),restart_attempted=False)
    if state.get('phase')=='complete':
        assert len(results)==3
        assert all(r['full_benchmark'] and r['control_exact'] and r['official_evaluator'] for r in results.values())
        report['results']=results
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

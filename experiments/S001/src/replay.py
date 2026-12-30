import sys,os,subprocess as sp,concurrent.futures as cf
from pathlib import Path
src=Path(__file__).resolve().parent
root=Path(os.environ.get('FP_RUN','/kaggle/working/fp_pair_30')).resolve()
steps=['base','pairmetrics','source','intervene','compare','cutoff','replace','nulls','pilot','piloteval','asym','responses','interaction']
def run(gpu):
    name='sketchy_'+str(gpu+1);dst=root/name;dst.mkdir(exist_ok=True,parents=True)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
    if not env.get('FP_CLIP'):
        ck,=Path('/kaggle/input').glob('datasets/*/*/ViT-B-32.pt');env['FP_CLIP']=str(ck)
    for stage in steps:
        log=dst/(stage+'.log');ok=dst/(stage+'.ok')
        if ok.exists():continue
        if log.exists():raise RuntimeError(f'Check existing run before resuming: {log}')
        print(name,stage,flush=True)
        with log.open('x') as f:
            sp.run([sys.executable,'-Bu',str(src/(stage+'.py')),name],cwd=dst,env=env,stdout=f,stderr=sp.STDOUT,check=True)
        ok.touch()
if __name__=='__main__':
    with cf.ThreadPoolExecutor(2) as pool:list(pool.map(run,[0,1]))
    for key in ['pack','pack_pair']:sp.run([sys.executable,str(src/(key+'.py'))],env=dict(os.environ,FP_RUN=str(root)),check=True)




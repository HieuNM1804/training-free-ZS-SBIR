"""Generate blind QG rankings and the ablation needed for the registered strata."""
from cr_ballot import wait_for,file_hash,memfile,panels
from ce_rivals import dominant
from ce_eval import load,post
from selcore import Path,time,t,save,init
from ce_matched import index

@t.inference_mode()
def baseline(j):
    wait_for("cr_ballot",j)
    for _ in range(1200):
        path=Path('ce_language.log')
        log=path.read_text() if path.is_file() else ''
        if 'Traceback' in log:raise RuntimeError(log[-500:])
        if 'DONE' in log:break
        time.sleep(4)
    else:raise TimeoutError('QG cache')
    V,m,F,A,G,T,Q,B=load(j)
    out={}
    for name,(ids,k) in panels(len(G)).items():
        M=index(G[ids],T,k)
        path=f'cr_qg_{name}{j}.npy'
        root=memfile(path,(len(Q),2,len(ids)))
        for i in range(0,len(Q),128):
            sl=slice(i,i+128)
            q=post(Q[sl],T)
            w=dominant(q,M,k)
            s=q@M.T
            alt=q.scatter(1,w[:,None],0.)@M.T
            rank=t.stack([s,alt],1).argsort(dim=2,descending=True,stable=True)
            root[sl]=rank.short().cpu().numpy()
        root.flush()
        del M
        out[name]=file_hash(path)
        print('QG ready',j,name,flush=True)
    out['native']=file_hash(f'native_ce{j}.npz')
    out['language']=file_hash(f'p376_ce{j}.npz')
    out['text']=file_hash('t_ce.npy')
    save('cr_qgrank',j,out)

if __name__=='__main__':
    init()
    for j in '12':
        baseline(j)
        t.cuda.empty_cache()
    print('DONE')

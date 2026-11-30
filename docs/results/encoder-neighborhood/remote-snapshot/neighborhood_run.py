from pathlib import Path
import sys,json,time
import torch
from neighborhood import measure,stats
P=Path('/kaggle/working/clip-rank');O=P/'encoder-neighborhood-audit'

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();x=torch.load(P/'independent-encoder-diagnosis'/(split+'.pt'),weights_only=True)
    label=dict(q=x['query_labels'],g=x['gallery_labels']);reports={};saved={}
    for direction,a,b,same in [('sketch_to_photo','q','g',False),('photo_to_sketch','g','q',False),('sketch_to_sketch','q','q',True),('photo_to_photo','g','g',True)]:
        emb={n:(v[a],v[b]) for n,v in x['embeddings'].items()}
        values,conditional=measure(emb,label[a],label[b],same)
        comparisons={};classes=label[a].unique()
        for name in ('clip_visual','clip_semantic'):
            delta=values['dinov2']['purity']-values[name]['purity']
            macro=torch.stack([delta[label[a]==c].mean(0) for c in classes])
            idx=torch.randint(len(macro),(10000,len(macro)),generator=torch.Generator().manual_seed(137))
            comparisons['dinov2_minus_'+name]=dict(class_mean=macro.mean(0).tolist(),class_bootstrap_95=macro[idx].mean(1).quantile(torch.tensor([.025,.975]),dim=0).tolist())
        reports[direction]=dict(representations={n:{k:stats(v,label[a]) for k,v in d.items()} for n,d in values.items()},conditional=conditional,comparisons=comparisons)
        saved[direction]=values
    torch.save(dict(values=saved,query_labels=label['q'],gallery_labels=label['g'],selected=x['selected'],gallery_selected=x['gallery_selected']),O/(split+'.pt'))
    out=dict(split=split,reports=reports,k=[1,5,16,64],seconds=time.time()-start,gradients=False,training=False,novelty='diagnostic only')
    (O/(split+'.json')).write_text(json.dumps(out,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:main(s)
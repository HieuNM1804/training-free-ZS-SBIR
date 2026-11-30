from pathlib import Path
import sys,json,time,hashlib
import torch,nltk
P=Path('/kaggle/working/clip-rank');O=P/'taxonomic-abstraction-diagnosis'
sys.path.insert(0,str(P/'contour-occupancy'))
from data import load
from relations import verify
from analysis import read_words,summarize

@torch.inference_mode()
def main(split):
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    start=time.time();classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    paths,ql,q=load('sketch',classes);photos,gl,g=load('photo',classes)
    archive=Path('/usr/share/nltk_data/corpora/wordnet.zip')
    wn_hash=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert wn_hash=='cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59'
    pairs=torch.load(P/'radial-abstraction-diagnosis'/(split+'.pt'),weights_only=True)
    source=pairs['source'];same=pairs['within'];other=pairs['other']
    assert torch.equal(ql,gl[source]) and torch.equal(ql,gl[same])
    assert (ql!=gl[other]).all() and (source!=same).all()
    for i,j in enumerate(source.tolist()):assert Path(paths[i]).stem.rsplit('-',1)[0]==Path(photos[j]).stem
    out={};saved=dict(source=source,within=same,other=other,query_labels=ql)
    for vocabulary in ('original','public'):
        words=json.loads((P/'words.json').read_text()) if vocabulary=='original' else None
        banks={}
        for role in ('drawing','photo'):
            if vocabulary=='original':banks[role]=torch.load(P/(role+'.pt'),weights_only=True)
            else:
                obj=torch.load(P/'public-vocabulary-control'/(role+'-bank.pt'),weights_only=True)
                if words is None:words=obj['words']
                assert words==obj['words'];banks[role]=obj['bank']
        qi=read_words(q,banks['drawing']);gi=read_words(g,banks['photo'])
        qw=[words[i] for i in qi.tolist()];gw=[words[i] for i in gi.tolist()]
        saved[vocabulary]=dict(words=words,query_word_ids=qi,gallery_word_ids=gi)
        out[vocabulary]={}
        for mode in ('first','all'):
            out[vocabulary][mode]={}
            for name,indices in [('source',source),('same',same),('other',other)]:
                report,codes=summarize(qw,gw,indices,ql,mode)
                out[vocabulary][mode][name]=report;saved[vocabulary][mode+'_'+name]=codes
    torch.save(saved,O/(split+'.pt'))
    result=dict(split=split,queries=len(q),reports=out,fixture=verify(),wordnet_sha256=wn_hash,
        seconds=time.time()-start,gradients=False,training=False,source_pairing_verified=True)
    (O/(split+'.json')).write_text(json.dumps(result,indent=2));print('DONE',split,flush=True)

if __name__=='__main__':main(sys.argv[1])

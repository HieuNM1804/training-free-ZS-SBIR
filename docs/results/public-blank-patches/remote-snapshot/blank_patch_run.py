"""Full original-image retrieval with blank-token and count-matched controls."""
from pathlib import Path
import sys,json,time,torch
from torch.utils.data import DataLoader
from torch.nn.functional import normalize
from text_encoder import FrozenTextEncoder,digest
from blank_patch_encoder import encode_pruned,occupied
from lean_index import LeanPublicIndex
from evaluation import evaluate
P=Path('/kaggle/working/clip-rank');O=P/'public-blank-patches'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'register-mechanism-audit')]
import data
from dataset import Images

@torch.inference_mode()
def extract(model,paths,reference):
    features={m:[] for m in ['native','blank','matched_random']};counts=[]
    checks={'native_forward_error':0.,'cache_feature_error':0.,'singleton_feature_error':0.}
    loader=DataLoader(Images(paths),batch_size=128,shuffle=False,num_workers=2,pin_memory=True)
    for step,pixels in enumerate(loader):
        pixels=pixels.cuda(non_blocking=True)
        for mode in features:
            z,n=encode_pruned(model,pixels,mode);features[mode].append(z.cpu())
            if mode=='blank':counts.append(n.cpu())
            if step==0:
                if mode=='native':
                    native=normalize(model.encode_image(pixels).float(),dim=1)
                    checks['native_forward_error']=float((native-z).abs().max())
                else:
                    singles=torch.cat([encode_pruned(model,pixels[i:i+1],mode)[0] for i in range(8)])
                    checks['singleton_feature_error']=max(checks['singleton_feature_error'],float((singles-z[:8]).abs().max()))
        checks['cache_feature_error']=max(checks['cache_feature_error'],float((features['native'][-1]-reference[step*128:step*128+len(pixels)]).abs().max()))
        if step%20==0:print('ENCODING',step,len(loader),checks,flush=True)
    assert max(checks.values())<3e-5
    return {k:torch.cat(v) for k,v in features.items()},torch.cat(counts),checks

@torch.inference_mode()
def run(split):
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    paths,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes);del classes
    encoder=FrozenTextEncoder();start=time.time()
    mean=torch.tensor([.48145466,.4578275,.40821073],device='cuda')[None,:,None,None]
    std=torch.tensor([.26862954,.26130258,.27577711],device='cuda')[None,:,None,None]
    white=torch.ones((1,3,224,224),device='cuda')
    assert int(occupied((white-mean)/std).sum())==0
    white[:,:,33,65]=0
    occupied_indices=occupied((white-mean)/std).nonzero()
    assert occupied_indices.tolist()==[[0,9]]
    features,counts,checks=extract(encoder.model,paths,q[:,0])
    checks.update(encoding_seconds=time.time()-start,mean_retained_patches=float(counts.float().mean()),
                  min_retained_patches=int(counts.min()),max_retained_patches=int(counts.max()))
    torch.save({'features':features,'retained_patches':counts},O/(split+'-features.pt'))
    index=LeanPublicIndex.load(P/'public-lean-index'/(split+'-index.pt'))
    reference=torch.load(P/'public-lean-index'/(split+'.pt'),weights_only=True)
    reports={};saved={'query_labels':ql,'gallery_labels':gl}
    for mode,z in features.items():
        ap,precision,metric=evaluate(z.cuda(),g.cuda(),ql,gl,split,lambda a,b:index.score(a),data._retrieval_metrics)
        reports[mode]={'mAP':float(ap.mean()*100),'precision':float(precision.mean()*100),
                       'delta_mAP':float((ap-reference['ap']).mean()*100),**metric}
        if mode=='native':assert abs(reports[mode]['delta_mAP'])<.001
        saved[mode+'_ap']=ap;saved[mode+'_precision']=precision
        print(split,mode,reports[mode],flush=True)
    encoder.verify();torch.save(saved,O/(split+'.pt'))
    (O/(split+'.json')).write_text(json.dumps({'split':split,'queries':len(q),'gallery':len(g),
        'reports':reports,'encoding_checks':checks,'parameter_hash':digest(encoder.model),
        'white_threshold':254.5,'matched_random_seed':137,'target_labels_in_inference':False,
        'image_augmentation':False,'training':False,'gradients':False},indent=2))

if __name__=='__main__':
    for split in sys.argv[1:]:run(split)

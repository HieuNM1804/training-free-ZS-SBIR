"""Leave-one-concept-out intervention on a fixed eight-word query."""
from pathlib import Path
import json,os,re,sys,time
import torch
from torch.nn.functional import normalize
P=Path('/kaggle/working/clip-rank');B=P/'baseline-k8-sum-branch/package';O=P/'concept-roles-v1'
sys.path.insert(0,str(B));os.environ['SBIR_DATA_ROOT']=str(P)
from original_data import load_split
from predict import load_model
from ablation_protocol import protocol
from diagnostics import per_query_metrics
from vector_query import vector_query


def summary(x):
    return dict(count=x.numel(),mean=float(x.mean()) if x.numel() else None,
        positive_fraction=float((x>1e-5).float().mean()) if x.numel() else None,
        negative_fraction=float((x< -1e-5).float().mean()) if x.numel() else None)


@torch.inference_mode()
def main(split):
    start=time.time();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    q,g,ql,gl,coverage=load_split(split);sample=torch.load(P/'semantic-bottleneck-v1'/(split+'-ap.pt'),weights_only=True)
    ix=sample['indices'];q=q[ix];ql=ql[ix];groups=sample['groups'];paths=sample['paths']
    bank=torch.load(B/'raw-text-bank.pt',weights_only=True,map_location='cuda')
    source=normalize(bank['source'].double(),dim=-1);target=normalize(bank['target'].double(),dim=-1)
    values,ids=(normalize(q.double(),dim=-1)@source.T).topk(8,-1);weights=(100*values).softmax(-1)
    base=load_model('cuda');conditions={}
    def build(w):return vector_query(base,q,torch.zeros(len(q),601,device='cuda',dtype=torch.float64).scatter_(1,ids,w))
    conditions['native']=build(weights)
    one=torch.zeros_like(weights);one[:,0]=1.;conditions['top1_only']=build(one)
    for rank in range(8):
        w=weights.clone();w[:,rank]=0.;w=w/w.sum(-1,keepdim=True)
        conditions['drop_rank'+str(rank+1)]=build(w)
    # All intervention representations are fixed before diagnostic labels.
    words=json.loads((B/'words.json').read_text());classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    canon=lambda s:re.sub('[^a-z0-9]','',s.lower());lookup={canon(w):i for i,w in enumerate(words)}
    truth=torch.tensor([lookup.get(canon(classes[i]),-1) for i in ql.tolist()]);covered=truth>=0
    metric=per_query_metrics();rows=[];saved={}
    for name,z in conditions.items():
        ap,pr,mk,pk=metric(z,g,ql,gl,split);saved[name]=dict(ap=ap,precision=pr);delta=ap-saved['native']['ap']
        row=dict(condition=name,mAP=float(ap.mean()),precision=float(pr.mean()),map_k=mk,p_k=pk,delta_native=float(delta.mean()),
            groups={k:dict(count=int(m.sum()),mAP=float(ap[m].mean()),delta=float(delta[m].mean())) for k,m in groups.items()})
        rows.append(row);print('RESULT',split,json.dumps(row),flush=True)
    impact=torch.stack([saved['native']['ap']-saved['drop_rank'+str(j+1)]['ap'] for j in range(8)],-1)
    ids=ids.cpu();weights=weights.cpu();matches=ids==truth[:,None]
    roles={}
    for group,mask in groups.items():
        role={
            'all_entries':summary(impact[mask]),
            'exact_name_entries':summary(impact[mask[:,None]&matches]),
            'non_exact_entries':summary(impact[mask[:,None]&~matches]),
            'non_top1_entries':summary(impact[mask,1:]),
            'barycenter_vs_top1':summary(saved['native']['ap'][mask]-saved['top1_only']['ap'][mask]),
            'by_rank':[summary(impact[mask,j]) for j in range(8)]
        }
        roles[group]=role
    # Descriptive associations cannot be used as a fitted decision rule.
    tt=target[ids.cuda()];affinity=tt@tt.transpose(-1,-2)
    redundancy=(affinity-torch.eye(8,device='cuda')[None]).sum(-1)/7
    centered=normalize(target-target.mean(0),dim=-1)
    truth_affinity=(centered[ids.cuda()]*centered[truth.clamp_min(0).cuda(),None]).sum(-1).cpu()
    metrics={'posterior_weight':weights,'mean_target_redundancy':redundancy.cpu(),'correct_name_target_affinity':truth_affinity}
    association={}
    for name,value in metrics.items():
        valid=covered[:,None].expand(-1,8) if name.startswith('correct') else torch.ones_like(value,dtype=torch.bool)
        a=value[valid].double();b=impact[valid].double();a=a-a.mean();b=b-b.mean()
        association[name]=float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-30))
    report=dict(split=split,sampled_queries=len(q),gallery=len(g),full_benchmark=False,diagnostic_only=True,results=rows,roles=roles,
        positive_impact_definition='Removing this word reduces AP after renormalizing remaining original weights; positive does not prove semantic correctness.',
        descriptive_correlations=association,truth_names_for_analysis_only=True,coverage=coverage,protocol=protocol(),
        training=False,gradients=False,augmentation=False,ensemble=False,parameters_selected_on_unseen=False,seconds=time.time()-start)
    (O/(split+'.json')).write_text(json.dumps(report,indent=2))
    torch.save(dict(results=saved,indices=ix,paths=paths,ids=ids,weights=weights,truth=truth,impact=impact,diagnostics=metrics),O/(split+'-evidence.pt'))
    print('COMPLETE',split,flush=True)


if __name__=='__main__':main(sys.argv[1])

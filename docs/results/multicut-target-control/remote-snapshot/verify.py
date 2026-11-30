"""Independent graph/trace replay and report validation; Kaggle only."""
from pathlib import Path
import hashlib,json,math,sys,zipfile
import numpy as np
import torch
P=Path('/kaggle/working/clip-rank');O=P/'multicut-target-control';R=P/'fresh-runtime-recovery'
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
from metrics import quality

def scalar_costs(x):
    x=x/np.sqrt(np.square(x).sum(1,keepdims=True))
    pairs=[(i,j,float(np.dot(x[i],x[j]))) for i in range(len(x)) for j in range(i+1,len(x))]
    lo=min(z for i,j,z in pairs);hi=max(z for i,j,z in pairs);out=np.zeros((len(x),len(x)))
    for i,j,s in pairs:
        probability=np.float32(float(f'{(s-lo)/(hi-lo):.6f}'))
        odds=np.float32(max(np.float32(.001),probability)/max(np.float32(.001),np.float32(1)-probability))
        out[i,j]=out[j,i]=np.float32(math.log(float(odds)))
    return out

def replay(matrix,trace):
    groups={i:[i] for i in range(len(matrix))};initial=np.triu(matrix,1).sum();total=0.;max_error=0.
    for item in trace['trace']:
        keys=sorted(groups);membership=np.zeros((len(matrix),len(keys)))
        for k,key in enumerate(keys):membership[groups[key],k]=1.
        weights=membership.T@matrix@membership;np.fill_diagonal(weights,-np.inf)
        left,right=item['left'],item['right'];gain=float(weights[keys.index(left),keys.index(right)])
        error=max(abs(gain-item['gain']),abs(gain-weights.max()));max_error=max(max_error,error)
        assert error<1e-7 and gain>0
        groups[left]+=groups.pop(right);total+=gain
    labels=np.empty(len(matrix),dtype=np.int64)
    for i,key in enumerate(sorted(groups)):labels[groups[key]]=i
    cut=float(np.triu(matrix*(labels[:,None]!=labels[None,:]),1).sum())
    assert abs(initial-cut-total)<1e-7
    remaining=[float(matrix[np.ix_(a,b)].sum()) for i,a in enumerate(groups.values()) for b in list(groups.values())[:i]]
    assert max(remaining,default=0)<=1e-7
    return labels,{'groups':len(groups),'maximum_trace_error':max_error,'cut_energy_error':abs(cut-trace['cut_energy'])}

def same(a,b):
    if len(a)!=len(b):return False
    pairs=np.unique(np.stack([a,b],axis=1),axis=0)
    return len(pairs)==len(np.unique(a))==len(np.unique(b))

@torch.inference_mode()
def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    source=json.loads((R/'artifact-manifest.json').read_text())
    for name,digest in source.items():
        assert hashlib.sha256((P/name).read_bytes()).hexdigest()==digest,(name,'executed source drift')
    verification={};repair={};score_table={}
    for split in ['sketchy_1','sketchy_2','tuberlin']:
        saved=torch.load(O/(split+'.pt'),weights_only=True)
        raw=torch.load(O/(split+'-graphs.pt'),weights_only=True)
        old=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)
        full=torch.load(P/'target-vocabulary-full'/(split+'.pt'),weights_only=True)
        report=json.loads((O/(split+'.json')).read_text());sel=saved['selected']
        assert torch.equal(sel,old['selected']) and torch.equal(saved['query_labels'],full['query_labels'][sel])
        assert torch.equal(saved['gallery_labels'],full['gallery_labels'])
        qa,ga=old['partitions']['budget'];nq=int(qa.max())+1
        a=raw['query_centroids'].numpy();b=raw['photo_centroids'].numpy();w=raw['joint_cost'].numpy()
        matrices={'joint':w,'query':raw['query_cost'].numpy(),'photo':raw['photo_cost'].numpy()}
        cost_errors={k:float(np.abs(scalar_costs(x)-matrices[k]).max()) for k,x in [('joint',np.concatenate([a,b])),('query',a),('photo',b)]}
        assert max(cost_errors.values())==0.,cost_errors
        mappings={};trace_checks={}
        for key,matrix in [('independent_query',w[:nq,:nq]),('independent_photo',w[nq:,nq:]),('joint',w),('separate_query',matrices['query']),('separate_photo',matrices['photo'])]:
            mappings[key],trace_checks[key]=replay(matrix,report['construction']['traces'][key])
        for method,qkey,gkey in [('independent','independent_query','independent_photo'),('separate_scale','separate_query','separate_photo')]:
            qc,gc=saved['partitions'][method]
            assert same(mappings[qkey][qa.numpy()],qc.numpy()) and same(mappings[gkey][ga.numpy()],gc.numpy())
        joint=mappings['joint'];qc,gc=saved['partitions']['joint']
        # Recover atom labels from first sample in each archived atom, preserving cross-domain equality.
        representatives_q=[int(torch.where(qa==i)[0][0]) for i in range(nq)]
        representatives_g=[int(torch.where(ga==i)[0][0]) for i in range(len(b))]
        assert same(joint,np.concatenate([qc[representatives_q].numpy(),gc[representatives_g].numpy()]))
        score_table[split]={name:row['mAP'] for name,row in report['reports'].items()}
        for name,row in report['reports'].items():
            assert abs(float(saved[name+'_ap'].mean()*100)-row['mAP'])<2e-5
            assert report['checks'][name]['ap_max_error']<2e-6 and report['checks'][name]['precision_max_error']<2e-6
        for name,prior in [('baseline','augmented'),('donor64','augmented_donor64')]:
            assert float((saved[name+'_ap']-full[prior+'_ap'][sel]).abs().max())<2e-6
        # Preserve original output before fixing empty-ID rows in quality diagnostics only.
        original=O/(split+'-original-report.json')
        assert not original.exists();original.write_bytes((O/(split+'.json')).read_bytes())
        new_quality={}
        for method,(qpart,gpart) in saved['partitions'].items():
            new_quality[method]={'query':quality(torch.unique(qpart,sorted=True,return_inverse=True)[1],full['query_labels']),
                                 'photo':quality(torch.unique(gpart,sorted=True,return_inverse=True)[1],full['gallery_labels'])}
        repair[split]={'old':report['quality'],'new':new_quality,'score_tensors_sha256':hashlib.sha256((O/(split+'.pt')).read_bytes()).hexdigest()}
        report['quality']=new_quality;report['quality_reporting_fix']='Compact IDs separately for group-quality counts only; ranking and partitions unchanged.'
        (O/(split+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
        within_q=w[:nq,:nq][np.triu_indices(nq,1)];within_g=w[nq:,nq:][np.triu_indices(len(b),1)];cross=w[:nq,nq:].ravel()
        statistics={k:{'positive_fraction':float((values>0).mean()),'mean_cost':float(values.mean()),'minimum':float(values.min()),'maximum':float(values.max())} for k,values in [('query',within_q),('photo',within_g),('cross',cross)]}
        verification[split]={'cost_errors':cost_errors,'trace_checks':trace_checks,'edge_statistics':statistics,'native_recovery':json.loads((R/(split+'-dependencies.json')).read_text()),'evaluator_checks':report['checks']}
    # Original reports, including any NaN quality rows, are preserved verbatim for provenance.
    (O/'quality-reporting-repair.json').write_text(json.dumps(repair,indent=2))
    (O/'verification.json').write_text(json.dumps({'splits':verification,'scores':score_table,'source_hashes_verified':True,'training':False,'gradients':False},indent=2,allow_nan=False))
    print(json.dumps({'scores':score_table,'edge_statistics':{s:v['edge_statistics'] for s,v in verification.items()}},indent=2),flush=True)

if __name__=='__main__':main()

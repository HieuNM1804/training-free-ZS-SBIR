from pathlib import Path
import json,hashlib,torch,zipfile
O=Path('/kaggle/working/clip-rank/dominant-value-mediation')

def main():
    assert Path('/kaggle/working').is_dir();torch.set_num_threads(1)
    manifest=json.loads((O/'source-manifest.json').read_text())
    assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==h for n,h in manifest.items())
    reports={}
    for split in ('sketchy_1','sketchy_2'):
        r=json.loads((O/(split+'.json')).read_text())
        assert r['parameters_before']==r['parameters_after']
        assert max(r['mechanism_checks'].values())<2e-6
        for name,v in r['metric_checks'].items():
            if isinstance(v,dict):assert v['ap_max_error']<2e-6 and v['precision_max_error']<2e-6
            else:assert v<2e-6
        x=torch.load(O/(split+'-features.pt'),weights_only=True);records=x['records'];summary={}
        for flip in (0,1):
            low=records['low_relevance-norm-'+str(flip)];matched=records['norm_matched-norm-'+str(flip)]
            ratio=matched/low.clamp_min(1e-12)
            summary[str(flip)]=dict(norm_ratio_quantiles=ratio.quantile(torch.tensor([.05,.5,.95])).tolist(),
                low_attention_mean=float(records['low_relevance-attention-'+str(flip)].mean()),
                matched_attention_mean=float(records['norm_matched-attention-'+str(flip)].mean()))
            for name in ('high_attention','low_relevance','shifted','norm_matched'):
                ids=records[name+'-index-'+str(flip)];assert ((ids>=0)&(ids<49)).all()
        torch.save(dict(selected=x['selected'],records=records),O/(split+'-records.pt'))
        reports[split]=dict(mechanism_checks=r['mechanism_checks'],norm_matching=summary,
            features_sha256=hashlib.sha256((O/(split+'-features.pt')).read_bytes()).hexdigest())
    out=dict(source_hashes_verified=True,parameter_hashes_verified=True,reports=reports,
        verification_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (O/'verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out),flush=True)
    with zipfile.ZipFile(O/'evidence.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(O.iterdir()):
            if f.is_file() and (f.suffix in ('.py','.json','.log') or (f.suffix=='.pt' and 'features' not in f.name)):z.write(f,f.name)
    raw=(O/'evidence.zip').read_bytes();meta=dict(bytes=len(raw),chunks=(len(raw)+119999)//120000,sha256=hashlib.sha256(raw).hexdigest())
    (O/'export-meta.json').write_text(json.dumps(meta));print('EXPORT',json.dumps(meta),flush=True)

if __name__=='__main__':main()

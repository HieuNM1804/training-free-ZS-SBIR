from paired import *
import csv

def compute(f):
    out=summary(f);details={};g=good[y];h=H['q'][:,1,0,2];fp=H['q'][:,1,0,0]
    for k in ['Dot','Cos']:
        base=f[k+'R'];new=f[k+'QFP'];a=base[:,0];e=base[:,2]==0
        delta=lambda x:f[k+x][:,0]-a
        a1=delta('QFP');a2=delta('PFP')
        details[k]=dict(q_minus_p=ci(a1-a2),interaction=ci(delta('FP')-a1-a2),
         contrast_beta_q=ci(delta('QImg0')-delta('QTxt0')),contrast_beta_p=ci(delta('PImg0')-delta('PTxt0')),
         strata={})
        for tag,mask in [('recover',g&~h&fp),('forget',g&h&~fp),('stable_hit',g&h&fp),('stable_miss',g&~h&~fp),('excluded',~g),('hit',g&h),('miss',g&~h)]:
            details[k]['strata'][tag]=dict(n=int(mask.sum()),base=a[mask].mean(),after=new[mask,0].mean(),better=int((a1[mask]>0).sum()),contribution=ci(a1*mask),empty=int(e[mask].sum()))
    a=f['DotR'];b=f['CosR'];t=a[:,0]-b[:,0];e=a[:,2]==0;r=b[:,2]==0
    details['dot_vs_cos']=dict(gap=ci(t),empty_delta_pp=ci(100*(e.astype(float)-r)),both=int((e&r).sum()),new_blank=int((e&~r).sum()),rescued=int((r&~e).sum()),from_miss=ci(t*~h*g),from_hit=ci(t*h*g),other=ci(t*~g),only_cos_blank=ci(t*r),both_nonempty=ci(t*~(e|r)),lost_group=ci(t*e*~r),margin_FP=ci(f['DotFP'][:,0]-f['CosFP'][:,0]),change=ci(f['DotFP'][:,0]-f['CosFP'][:,0]-t))
    return out,details
if __name__=='__main__':
    out,more=compute(read())
    (R/'attribution.json').write_text(json.dumps(dict(by_mode=out,pairs=more),indent=2,allow_nan=False))
    for k,v in out.items():print(k,round(v['ap'],4),v['empty'],v['delta'],v.get('mean_error',''))
    print(more['dot_vs_cos'])

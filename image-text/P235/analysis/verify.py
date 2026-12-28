from compute import compute
from paired import *
from matched import matched, Q, P, F, g
from within import within
import csv,zipfile
f=read();out,more=compute(f)
assert len(np.unique(q))==14179 and (z['py']<25).all()
for k in Cref:assert abs(out[k]['mean_error'])<.01,(k,out[k])
for k in ['Dot','Cos']:
    t=more[k]['strata'];tags=['recover','forget','stable_hit','stable_miss','excluded']
    assert sum(t[l]['n']for l in tags)==len(q)
    assert abs(sum(t[l]['contribution'][0]for l in tags)-out[k+'QFP']['delta'][0])<.001
    for l in ['QFP','PFP','QAlt','PAlt','QImg0','PImg0','QTxt0','PTxt0']:
        assert out[k+l]['empty']==out[k+'R']['empty']+out[k+l]['lost']-out[k+l]['fixed']
for l in ['QFP','PFP','QImg0','PImg0','QAlt','PAlt','QTxt0','PTxt0']:
    more['dot_vs_cos']['interaction_'+l]=ci(f['Dot'+l][:,0]-f['Cos'+l][:,0]-f['DotR'][:,0]+f['CosR'][:,0])
rows=matched(f);s=within(f)
res=dict(conditions=out,contrasts=more,sources=rows,within_source=s,literal=J)
(R/'decision.json').write_text(json.dumps(res,indent=2,allow_nan=False))
with (R/'modes.csv').open('w',newline='')as file:
    wr=csv.writer(file);wr.writerow(['mode','mAP','P100','hits200','zero200','fixed','new_blank','delta','lower','upper','positive_classes'])
    for k,v in out.items():wr.writerow([k,*[v[l]for l in ['ap','p100','hits','empty','fixed','lost']],*v['delta']])
for k,v in out.items():print(k,round(v['ap'],4),v['empty'],v['delta'],round(v.get('mean_error',0),6))
print(more['dot_vs_cos']);print(rows);print(s['same_source']);

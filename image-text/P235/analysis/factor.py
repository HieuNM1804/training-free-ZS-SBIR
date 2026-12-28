from paired import *
from matched import g,Q,F,P
f=read();out={}
# f columns from the frozen paths encoder, no new scores or sample selection.
for k,i in [('q',0),('p',1)]:
 v=z[k+'y'];ok=good[v];h=H[k][:,1,i,:].astype(float)
 def change(a,b):return ci((h[:,a]-h[:,b])*100,v,good)
 out[k]=dict(route_to_message_fixed_beta=change(1,2),message_remove_beta=change(0,1),route_remove_beta=change(3,2),cls_to_route=change(2,4),message_no_beta_vs_route=change(0,2),rates=(100*h[ok].mean(0)).tolist())
for mode in ['Dot','Cos']:
 mask=(f[mode+'R'][:,2]==0)&g&~Q;h=H['q'][:,1,0,:];n=int(mask.sum())
 q1=f[mode+'QFP'];q2=f[mode+'PFP'];base=f[mode+'R'];a=base[:,2]==0
 out[mode]=dict(n=n,recovers=h[mask].sum(0).tolist(),still_miss_all=int((~h[mask].any(axis=1)).sum()),both_text_miss=int((mask&~H['q'][:,1,:,2].any(axis=1)).sum()),fp_visual_interaction=ci(q1[:,0]-q2[:,0]),gain100=[int(((u1[:,2]>=100)&a).sum())for u1 in [q1,q2]],new_blank_qfp=int(((q1[:,2]==0)&~a).sum()))
for k in ['Dot','Cos']:
 a=out[k];assert a['n']==a['still_miss_all']+int((H['q'][:,1,0,:].any(axis=1)&g&~Q&(f[k+'R'][:,2]==0)).sum())
print(json.dumps(out,indent=1));(R/'factor.json').write_text(json.dumps(out,indent=2))

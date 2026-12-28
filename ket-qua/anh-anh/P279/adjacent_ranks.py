from audit import *
# Post-hoc paired diagnostic, comparing adjacent ranks on the same query.
def load_signal(i,k):
 d=next((A.parent/f'P{i}').glob(f'*/{k}/checksums.json')).parent
 m,y,x=read(d);return m,y,x,np.concatenate([np.load(d/f)['tokens']for f,h in json.loads((d/'checksums.json').read_text())])
rows=[['split','experiment','variant','n_queries','n_pairs','fraction_positive_on_selected','ap_delta','lo','hi','p_delta','first_vs_route','positive_part_single_switch']]
for k in [0,1]:
 m,y,x,q=load_signal(279,k);v=x[:,5:,0];pr=x[:,5:,1];b=x[:,1,0];print(k+1,len(y),v.shape)
 for i in [258,272,281,282,283]:
  n,t,u,top=load_signal(i,k);assert all(n[z]==m[z]for z in ['psha','qsha','model','gallery','indices']) and np.array_equal(y,t)
  assert top.ndim==3 and (top[:,0]==q[:,:10]).mean()>.99
  for a in range(1,top.shape[1]):
   hit=(q[:,:,None]==top[:,a,None,:]).any(-1);take=(~hit[:,10::2])&hit[:,11::2];num=take.sum(1);sel=num>0
   if sel.sum()<10:continue
   gap=lambda w:((w[:,11::2]-w[:,10::2])*take).sum(1)/np.maximum(num,1)
   d=gap(v);e=gap(pr);idx=11+2*take.argmax(1);w=np.where(sel,v[np.arange(len(v)),idx],b);base=ci(d[sel],y[sel]);row=[k+1,i,a,sel.sum(),num.sum(),(d[sel]>0).mean(),d[sel].mean(),base[1],base[2],e[sel].mean(),(w-b).mean(),np.maximum(w-b,0).mean()];rows.append(row)
   if a==1: print(i,sel.sum(),num.sum(),np.round(row[5:],3))
table(A/'adjacent_ranks.csv',rows)
print('rows',len(rows));print('first role per intervention')
for i in [258,272,281,282,283]: print(i, list(csv.DictReader((A.parent/f'P{i}/scores.csv').open()))[2]['role'])

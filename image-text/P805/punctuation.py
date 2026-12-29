import numpy as np,csv,json,hashlib
from pathlib import Path
bank=json.loads(Path('bank.json').read_text());rows=[]
for j,w in enumerate(bank):
 k=j//4;z=np.load(f'p805{k}.npz');assert z['code']==hashlib.sha256(Path('p805.py').read_bytes()).hexdigest();c=z['classes'].tolist().index(w);I=z['words'][j];m=z['y']==c;assert m.sum()==40
 for col,b in zip(['default','all_long','target_long','others_long','comma_q','comma_p','comma_both','period_q','period_p','period_both'],[0,1]+list(range(2+8*j,10+8*j))):
  a=100*z['ap'].astype(float);t=z['top'][m,b];pc=z['pc'][:,j,b];r=[w,col,a[m,b].mean(),sum(t==I),pc[c],pc.sum()-pc[c],(a[~m,b]-a[~m,0]).mean()];rows.append(r)
with open('punctuation.csv','w',newline='')as f:csv.writer(f).writerows([['name','variant','AP','true_q_top1','true_p_top1','false_p_top1','other_mAP_delta'],*rows])
x=np.array([r[2:] for r in rows]).reshape(8,10,5);print('AP, true sketch, photo TP,FP, other AP');print(x.mean(0).round(3));print('paired period minus comma');print((x[:,7:]-x[:,4:7]).mean(0).round(3));print('wins vs default',((x[:,:,0]-x[:,:1,0])>0.0001).sum(0));print('wins period over comma',((x[:,7:,0]-x[:,4:7,0])>0).sum(0))

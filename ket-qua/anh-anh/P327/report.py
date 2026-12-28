from split_source import sides
from audit import *
from access import words
bank=words();rows=[['split','class','n','lost','new','DD','axis','lost_raw','lost_center','lost_prob','new_raw','new_center','new_prob','first_raw','first_center','first_prob','rnd_raw','rnd_center','rnd_prob','prob_before','prob_after','logit_delta','centered_delta','true_centered_delta']];stats=[['split','column','delta','lo','hi','won','classes']]
for k in [0,1]:
 z=np.load(A/f'{k}.npz');src=np.load(A.parent/f'P291/source{k}.npz');a=np.load(A.parent/f'P326/{k}.npz');names=json.loads((A.parent/f'P308/{k}encoded.json').read_text())['names'];x=z['ap'].astype(float)*100;y=z['y'];v=z['logits'];ids=z['ids'];w=np.load(A.parent/f'P301/{k}.npz')['w'];assert np.array_equal(sides(src['src'],src['y']),z['side']) and np.array_equal(y,src['y']) and np.array_equal(y,a['y']);assert np.array_equal(z['ap'][:,:2].T,a['ap'][[0,3]]) and np.isfinite(x).all()
 for j in range(2,14):stats.append([k+1,rows[0][5+j],*ci(x[:,j]-x[:,1],y)[:5]])
 for j,name in enumerate(names):
  g=y==j;cols=[' / '.join(bank[i] for i in np.unique(ids[g,k0])) for k0 in [0,1]];l=v[g].mean(0);row=[k+1,name,int(g.sum()),*cols,*x[g].mean(0),l[2,0],l[3,0],l[1,0]-l[0,0],l[5,0]-l[4,0],l[5,4]-l[4,4] if w[j]>=0 else ''];rows.append(row)
  if name in ['songbird','skyscraper','window','butterfly']:print(row[:5],np.round(row[5:23],4))
 print(k+1,np.round(x.mean(0),3))
table(A/'classes.csv',rows);table(A/'stats.csv',stats)

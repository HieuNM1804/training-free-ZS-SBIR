from audit import *
p=A.parent;rows=[['ext','group','n','DD','best_select','upper','ci_low','ci_high','max_gain','lo','hi','mandatory_loss_share','zero_hit','no_possible_hit']];checks=[]
for file,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/file)==h
for k in range(2):
 z=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');m=json.loads((p/'P376/checks.json').read_text())[k]
 assert str(z['gridsha'])==m['features'] and all(str(z[t])==m[t] for t in ('gallery','psha','qsha'))
 for tag in ('ranks','y','w','scores'):assert np.array_equal(z[tag],b[tag]),tag
 y=z['y'];assert len(y)==m['n'];r=z['ranks'];s=z['scores'][:,k,:].astype(float)*100;U,L,H,M,F,I,J,N=z['diag'].T;U=100*U;D=s[:,0];B=s.max(1)
 assert np.all((B<=U+.0001)&(U<=100.00001)&(I<=J)&(L<=H)&(H<=M)&(M>0)) and (N==[17100,12552][k]).all()
 if k==0:assert np.array_equal(L,M) and np.array_equal(H,M)
 for role,sel in [('all',np.ones(len(y),bool)),('miss32',(r>32).all(1)),('always512',(r>512).all(1)),('absent',z['w']<0),('other',(r>0).all(1)&(r<=32).any(1))]:
  v=U[sel];d=D[sel];u=y[sel];line=[k+1,role,int(sel.sum()),d.mean(),B[sel].mean(),*ci(v,u)[:3],*ci(v-d,u)[:3],(100-v).sum()/(100-d).sum(),int(sum(B[sel]==0)),int(sum(H[sel]==0))];rows.append(line);print(*line[:3],np.round(line[3:12],5),line[12:])
 checks.append(dict(n=len(y),same_all_P376=True,violation=float(np.maximum(B-U,0).max()),mean_blocked=float((I/(M*(N-M))).mean()),forced_miss=int(sum(F>0))))
table(A/'bounds.csv',rows);(A/'checks.json').write_text(json.dumps(checks,indent=2))

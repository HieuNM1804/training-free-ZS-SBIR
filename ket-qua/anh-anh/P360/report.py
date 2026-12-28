from audit import A,read,ci,table,np
rows=[['split','no_name','group','method','n','win_rate','all_win','plurality','dd_ap','lost_while_winning','share_loss','all_win_delta','lo','hi']]
for k in range(2):
 z=np.load(A/f'{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');ap=x[:,1,0];rank=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']]
 prior=np.load(A.parent/f'P359/{k}.npz');assert np.array_equal(y,z['y']) and np.array_equal(prior['side'],z['side']) and np.array_equal(z['meta'],np.repeat([[0,0],[0,1],[1,0],[1,1]],3,axis=0))
 stats=z['counts'].reshape(2,2,3,len(y),3).mean(1)
 for ex in (0,1):
  for grp,mask in [('all',rank==rank),('outside',rank>512),('hit',(rank>0)&(rank<=32)),('missing',rank<=0)]:
   for j,name in enumerate(['zero','photo','sketch_LOO']):
    values=stats[ex,j,mask]*100;lost=(values[:,1]*.01)*(100-ap[mask]);share=lost.sum()/(100-ap[mask]).sum();gap=values[:,1]-stats[ex,0,mask,1]*100
    out=[k+1,ex,grp,name,mask.sum(),*values.mean(0),ap[mask].mean(),lost.mean(),100*share,*ci(gap,y[mask])[:3]];rows.append(out)
    if grp=='all' or (ex and grp=='outside'):print(k+1,ex,grp,name,np.round(out[5:],3))
table(A/'contrast.csv',rows)

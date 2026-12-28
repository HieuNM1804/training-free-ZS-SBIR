from audit import A,read,ci,table,np
rows=[['split','range','predictor','measure','n','value','lo','hi','wins','classes','pos','neg']]
for k in range(2):
 z=np.load(A/f'{k}.npz');old=np.load(A.parent/f'P357/{k}.npz'); m,y,x=read(A.parent/f'P350/residual350a/{k}')
 assert np.array_equal(y,z['y']) and np.array_equal(y,old['y'])
 for j,group in enumerate(['all','near','deep']):
  s=z['values'][:,j];obs,absent,present,equal=s[:,:16].reshape(len(y),4,4,6).transpose(1,2,0,3)
  n,t,margin,mass=obs;assert np.array_equal(obs,absent+present)
  assert np.allclose(t[:,:5]/n[:,:5]+.5,old['st'][:,j,0],atol=1e-7)
  assert np.allclose(margin[:,:5]/mass[:,:5],old['st'][:,j,1],atol=1e-7)
  for name,num,den in [('win',t,n),('frac_absent',absent[0],n),('absent_contrib',absent[1],n),('present_contrib',present[1],n),('within_present',present[1],present[0]),('margin',margin,mass),('null',s[:,-1],np.ones_like(n)),('diff',margin-s[:,-1]*mass,mass),('same_count_win',equal[1],equal[0]),('same_count_margin',equal[2],equal[3]),('pairs_same',equal[0],100*np.ones_like(n))]:
   for l,role in enumerate(['DD','project','mean','dist','shuffle','pop']):
    u=den[:,l]>0
    if not u.any():continue
    stat=ci(100*num[u,l]/den[u,l],y[u]);rows.append([k+1,group,role,name,u.sum(),*stat]);
    if (j==0 and l==1) or (j==2 and l==1 and name in ('diff','same_count_margin')):print(k+1,group,name,u.sum(),np.round(stat[:3],3))
table(A/'contrast.csv',rows)

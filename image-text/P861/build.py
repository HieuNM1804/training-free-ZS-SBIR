from pathlib import Path
s=Path('../P860/p860.py').read_text().splitlines()
s[0]='I=[15026,14728,2492]'
s[18]=s[19]=s[28]=s[29]=s[33]=s[34]=s[35]=s[36]=s[37]=s[53].split(' def src(')[0] if False else ''
s[22]=s[22].replace('tokens.shape[-1]','len(arr[0])')
s[38]=" T,_=t.load(root/f'frozen{k}.pt',map_location='cuda:0',weights_only=True);assert T.shape==(32875,512);wid=I[2*k];u=X[2*k,0,2*k];m=2;del w,ln,enc,tok,pos,proj"
s[40]=' G=(90*(P@T.T)).softmax(-1);assert G.isfinite().all()'
s[43]='  a=90*(q@T.T);b=a.clone();b[wid]=90*(q@u);p=a.softmax(0);r=b.softmax(0)'
s[44]='  return t.stack([t.cat([h@G.T,h[wid:wid+1]])for h in (p,r)]).cpu().numpy().tobytes()'
s[45]=s[45].replace('G[0,:,I[0 if k==0 else 2]]','G[:,wid]')
s[53]=s[53].replace("f=np.load('rows852.npz');",'');s[55]=''
s[60]=s[60].replace('N+601','N+1').replace('N+I[0 if k==0 else 2]','N')
s='\n'.join(s).replace('p860.npz','p861.npz')+'\n';compile(s,'p861.py','exec');Path('p861.py').write_text(s)

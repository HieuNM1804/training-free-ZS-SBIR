from pathlib import Path
s=Path('p806.py').read_text();a=s.index(' R=[U,L]');b=s.index(' R=t.stack',a)
s=s[:a]+''' old=U.clone();old[1,I[2]]=X[2,1,1]
 R=[U,change(dict(enumerate(choices))),change({j:6+c if c else 0 for j,c in enumerate(choices)}),change({2:5}),change({2:11}),change({7:4}),change({5:1}),change({2:2}),old]
'''+s[b:];a=s.index(';idx,y=(meta');b=s.index('cut=200 if k',a)
s=s[:a]+'''
 def src(i):return paths[i].parent.name,paths[i].stem.rsplit('-',1)[0]
 groups={src(i):j for j,i in enumerate(f['idx'])};assert len(groups)==len(f['idx']) and f['overlap']==0
 idx=[i for i in range(len(paths)) if src(i) in groups];assert not set(idx).intersection(meta['idx']);grp=[groups[src(i)] for i in idx];y=f['y'][grp];assert [C[j]for j in y]==[paths[i].parent.name for i in idx];print(len(idx),flush=True);'''+s[b:];a=s.index('   if choices is not None:\n    # Once');b=s.index('   if j in (0,len(y)',a)
s=s[:a]+'''   detail.append(a[:,I[2]].numpy())
'''+s[b:];a=s.index('prob=np.array(pr');b=s.index('top=np.array(top',a);s=s[:a]+'''grp=grp,'''+s[b:];s=s.replace('pr.append(a[:,I].numpy());','');compile(s,'p807.py','exec');Path('p807.py').write_text(s)

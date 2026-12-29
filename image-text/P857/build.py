from pathlib import Path
import json,numpy as np
exec(Path('../P852/prompts.py').read_text().split('for w,n,d in')[0])
for w,details in [('parrot',['the bird has a curved beak','the parrot can mimic speech','the parrot has long feathers','the parrot is a bird']),('snail',['the snail has a spiral shell','the snail moves very slowly','the snail has two feelers','the snail is a mollusk']),('window',['the window has a square frame','the window lets in light','the window has glass panes','the window is an opening'])]:
 I.append(keys.index(w));new[w]=[]
 for side in bank[w]:
  v=[side[0]+' '+u+'.'for u in details];new[w].append(v);print(w,[len(tok.encode(x))for x in v]);arr.extend([[49406]+tok.encode(x)+[49407]+[0]*(20-len(tok.encode(x)))for x in v])
Path('words.json').write_text(json.dumps(new,indent=1));s=Path('../P856/p856.py').read_text();s=f'I={I}\narr={arr}\n'+s[s.index('from pathlib'):];s=s[:s.index(' idx=[i for i in range(len(paths))')]+''' idx=list(range(len(paths)));u={v:j for j,v in enumerate(sorted(set(map(src,idx))))};grp=[u[src(i)]for i in idx];y=np.array([C.index(paths[i].parent.name)for i in idx]);cut=200 if k else N
'''+s[s.index(' with sp.Popen'):];Path('p857.py').write_text(s)

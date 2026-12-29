from pathlib import Path
s=Path('../P852/p853.py').read_text();s=s[:s.index(' idx=[i for i in range(len(paths))')]+''' idx=[i for i in range(len(paths)) if src(i) not in groups];other={v:j for j,v in enumerate(sorted(set(map(src,idx))))};grp=[other[src(i)]for i in idx];y=np.array([C.index(paths[i].parent.name) for i in idx]);assert len(idx)==[5598,5037][k] and not set(other)&set(groups);assert set(meta['idx']).issubset(idx);cut=200 if k else N
'''+s[s.index(' with sp.Popen'):];Path('p856.py').write_text(s)

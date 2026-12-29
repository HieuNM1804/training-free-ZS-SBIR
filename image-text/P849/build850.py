from pathlib import Path
s=Path('p849.py').read_text().replace('aps=[];h=[]','aps=[];extra=[];h=[]').replace('    kd=', '''    extra.append(metrics.evaluate_batch([(row,c) for row in r],labels,0 if k else 200,200)[:,0].numpy())
    kd=''' ).replace('detail=detail,ap=aps','detail=detail,ap=aps,cross=extra')
assert 'extra.append' in s and 'cross=extra' in s
Path('p850.py').write_text(s)

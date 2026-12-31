from relocate5_collect import status,collect,remote,R
import time,json,csv,hashlib,base64,zlib,contextlib,io
import numpy as np
for f,h in json.loads((R/'relocate5rest.json').read_text())['files'].items():
 assert hashlib.sha256((R/f).read_text(encoding='utf-8-sig').encode()).hexdigest()==h
 assert json.loads((R/'relocate5pilot.json').read_text())['files'][f]==h
rows=[]
for j in '12':
    for _ in range(25):
        log=status('rest');print('last',log.strip().splitlines()[-1],flush=True)
        if 'Traceback' in log:raise RuntimeError(log)
        if 'saved '+j+' ' in log or 'DONE rest' in log:break
        time.sleep(28)
    with contextlib.redirect_stdout(io.StringIO()):
        rest=collect('rest',j);full=collect('full',j)
    for tag,t in [('rest',rest),('full',full)]:
        print('result',j,tag,t['n'],t['fp'],t['swapped'],t['primary']['follow'],t['matched']['follow'],{k:round(v[0],4) for k,v in t['primary']['auc'].items()},flush=True)
    src=(R/'relocate5_verify.py').read_text(encoding='utf-8-sig')+f"\nprint('R5_VERIFY',json.dumps(verify(Path('/content/fp80_b32/patchstudy'),'{j}')))"
    v=remote(src,'Relocation independent verification '+j)
    checks=json.JSONDecoder().raw_decode(v.rsplit('R5_VERIFY ',1)[1].strip())[0]
    assert len(checks)==6
    for line in checks:
        if line[1] in ['primary','matched']:
            r=full[line[1]]; assert np.allclose(line[4:],r['follow'],atol=1.e-8) and r['pairs']==line[3] and r['queries']==line[2]
        print('check',line,flush=True);rows.append(line)
    with (R/'relocate5_sensitivity.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f);w.writerow('split subset queries pairs follow lo95 hi95'.split());w.writerows(rows)
print('verified',len(rows),flush=True)

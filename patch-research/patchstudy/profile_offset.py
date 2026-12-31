from send import R,run
import json,csv,time
src=(R/'profile_offset_core.py').read_text(encoding='utf-8-sig')
src=src.replace("print('CENTROID'+json.dumps(rows))", "_offset_result=json.dumps(rows);print('CENTROID'+_offset_result)")
out=run(src,'Estimate patch offset by within sketch displacement')
if 'CENTROID' not in out:
 time.sleep(3);out=run("print('CENTROID'+_offset_result)",'Read displacement estimates')
assert 'CENTROID' in out,out[:300];rows=json.loads(out.split('CENTROID')[-1]);assert len(rows)==48
with (R/'profile_offset.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow('split subset n feature best uniform_ink runner low_diff high_diff'.split());wr.writerows(rows)
for row in rows:
 print(*row[:4],*[round(x,4) for x in row[4:]])

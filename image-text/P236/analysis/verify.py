from report import *
from playwright.sync_api import sync_playwright
compile_html();f=R/'P236.html';print(f.resolve(),f.stat().st_size)
with sync_playwright() as pw:
 browser=pw.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True)
 pg=browser.new_page(offline=True);pg.goto(f.resolve().as_uri());print(pg.title());print(pg.locator('img').count(),pg.locator('table').count(),pg.locator('article').count());assert pg.locator('img').count()==36 and pg.evaluate('Array.from(document.images).every(i=>i.complete&&i.naturalWidth===224)');print(pg.locator('article').first.inner_text()[:340]);print(pg.locator('#e2 table').nth(2).inner_text()[:200]);
 for width in (1280,390):
  pg.set_viewport_size(dict(width=width,height=810));print(pg.evaluate('[document.body.scrollWidth,innerWidth]'));assert pg.evaluate('document.documentElement.scrollWidth<=innerWidth');pg.locator('a[href="#e1"]').click();assert pg.url.endswith('#e1')
 browser.close()
with (R/'scores.csv').open('w',encoding='utf-8-sig',newline='')as fp:
 w=csv.writer(fp);w.writerow(['split','mode','primary_mAP','mAP200','empty','top10_name_pct','top200_mean_hits'])
 for k in (0,1):
  d=R/str(k);s=readj(d/'summary.json');z=readj(R/'linear'/str(k)/'summary.json');
  for name,t in s['modes'].items():w.writerow([k+1,name,t['ap'],t['ap200'],t['empty'],t.get('name',''),t['hits']]);
  for name,t in z.items():w.writerow([k+1,name,t['primary'],t['ap'],t['empty'],'',''])
with zipfile.ZipFile(R/'analysis.zip','w',zipfile.ZIP_DEFLATED) as fp:
 for p in sorted(C.iterdir()):
  if p.suffix in {'.py','.md'}:fp.write(p,p.name)
print('checked',sum(1 for row in (R/'scores.csv').read_text().splitlines()),len(zipfile.ZipFile(R/'analysis.zip').namelist()))

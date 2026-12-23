"""Build a self-contained paired-source chart from the two reported CSVs."""

import csv
import json

from experiments.ext1_visual_error_audit.details import DIR

HTML = r"""<!doctype html>
<html lang="vi">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vị trí nét có dự báo thay đổi AP? · Sketchy Ext‑1</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#122a34;--muted:#4c6670;--line:#cedad8;--up:#096a63;--down:#ae451f;--base:#f4f6f1}
body{font:16px/1.5 "Segoe UI",Arial,sans-serif;background:var(--base);color:var(--ink);margin:0}
main{width:min(1080px,94%);margin:26px auto}
header{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:.78rem;letter-spacing:.08em;font-weight:650;color:var(--up)}
h1{font:normal clamp(1.65rem,3.6vw,2.6rem)/1.15 Georgia,serif;margin:.5em 0 .4em}
p{margin:0 0 .65em}
.lead{max-width:89ch;color:var(--muted);font-size:1.015rem}
.controls{display:flex;flex-wrap:wrap;gap:18px;margin:19px 0}
label{font-size:.84rem;font-weight:650;color:var(--muted)}
select{font:inherit;display:block;max-width:100%;color:var(--ink);background:white;border:1px solid #a3b6b7;padding:.51rem .66rem;border-radius:5px;margin-top:4px}
figure{background:white;border:1px solid var(--line);border-radius:12px;margin:0;display:grid;grid-template-columns:minmax(0,1fr) 264px;overflow:hidden}
.plot{padding:15px 16px 12px}
.legend{display:flex;flex-wrap:wrap;gap:10px 20px;color:var(--muted);font-size:.85rem;justify-content:space-between;align-items:center}
.legend b{font-size:1rem;color:var(--ink)}
#chart{position:relative;line-height:0}
svg{width:100%;display:block}
text{fill:var(--muted);font-size:14px}
line{stroke:#e3e9e8}
.zero{stroke:#739496;stroke-width:1.5}
circle{cursor:pointer;stroke:#fff;stroke-width:1.3;outline:0;transition:r .1s}
circle.sel,circle:focus{stroke:#142e38;stroke-width:2.5px}
#xlabel{text-align:center;font-size:.875rem;font-weight:600}
aside{background:#ecf2ee;border-left:1px solid var(--line);padding:21px}
#name{font-size:1.45rem;font-weight:700;margin-bottom:12px;overflow-wrap:anywhere}
.mini,.note{font-size:.84rem;color:var(--muted)}
.row{margin:8px 0 16px}
.row strong{display:block;font-size:1.7rem;line-height:1.12;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
#detail{font-size:.9rem;padding-top:11px;border-top:1px solid #bfd2cc;margin-top:12px}
.plus{color:var(--up)}
.minus{color:var(--down)}
.bottom{display:grid;grid-template-columns:1fr 1fr;gap:30px;margin-top:17px;font-size:.92rem}
.bottom strong{display:block;margin-bottom:4px}
a{color:var(--up);text-underline-offset:3px}
@media(max-width:780px){figure,.bottom{grid-template-columns:1fr}aside{border-left:0;border-top:1px solid var(--line);padding:14px 16px}.row{display:inline-block;width:49%;vertical-align:top}.row strong{font-size:1.34rem}.controls{gap:10px}.bottom{gap:8px}.plot{padding:13px 9px}main{margin-top:16px}#name{margin-bottom:2px}.lead{font-size:.92rem}}
</style>
<main>
<header><span>SKETCHY EXT‑1 · 25 LỚP · TẬP PHÁT TRIỂN</span><span>CLIP ViT-B/32 · ZERO-DATA</span></header>
<h1>Tập trung vào ít vùng hơn có giúp tìm đúng lớp?</h1>
<p class="lead">Mỗi chấm là một lớp. Trục ngang đo tín hiệu trên 50 ảnh nguồn của lớp đó. Trục dọc đo mức thay đổi AP trên 50 nguồn còn lại khi thay đầu đọc sketch bằng moment bậc hai. Chọn chấm để xem số liệu hoặc đảo hai nửa để kiểm tra.</p>
<div class="controls">
<label>Tín hiệu trên sketch<select id="metric"><option value="concentration">Ít ô ủng hộ hơn</option><option value="opposition">Nhiều đóng góp trái dấu hơn</option></select></label>
<label>Chia nguồn<select id="fold"><option value="A">Đo ở A, kiểm tra ở B</option><option value="B">Đo ở B, kiểm tra ở A</option></select></label>
<label>Lớp được chọn<select id="pick"></select></label>
</div>
<figure>
<div class="plot">
<div class="legend"><b id="ylabel"></b><span><span class="plus">● Tăng</span> &nbsp; <span class="minus">● Giảm</span></span><b id="rho"></b></div>
<div id="chart"></div>
<div id="xlabel"></div>
</div>
<aside aria-live="polite">
<div class="mini">Lớp đang xem</div>
<div id="name"></div>
<div class="row"><span id="metricname" class="mini"></span><strong id="xval"></strong></div>
<div class="row"><span id="gainname" class="mini"></span><strong id="yval"></strong></div>
<div id="detail"></div>
<p class="mini">Biểu đồ cân bằng theo nguồn. Đoạn trên lấy trung bình theo truy vấn trên cả hai nửa.</p>
</aside>
</figure>
<div class="bottom">
<div><strong id="aggregate"></strong><p id="cue"></p></div>
<div><strong>Giới hạn của phép đo</strong><p>Đây là phân tích sau chấm điểm. Hai nửa có chung gallery và cùng 25 lớp. Không dùng tín hiệu có nhãn để chọn phương pháp cho từng sketch. Biểu đồ chỉ đo ứng viên chính 70,330 mAP.</p></div>
</div>
<p class="note"><a href="support-class-gain.csv">Dữ liệu 25 lớp</a> · <a href="support-link.csv">Tương quan</a> · <a href="support.md">Cách đo</a> · <a href="bilinear-results.md">Đối chứng và kết luận</a></p>
</main>
<script>
const data=__DATA__, tests=__TEST__;
const $=s=>document.getElementById(s), fmt=(v,d=2)=>Number(v).toFixed(d).replace('.',','), signed=v=>(v>0?'+':'')+fmt(v);
data.forEach((d,i)=>$('pick').add(new Option(d.label,i)));
$('pick').value=String(data.findIndex(d=>d.label==='butterfly'));
function choose(index){
  const d=data[index], m=$('metric').value, a=$('fold').value, b=a==='A'?'B':'A';
  $('pick').value=String(index);
  $('name').textContent=d.label;
  $('metricname').textContent="Tỷ lệ ở nửa "+a;
  $('gainname').textContent="ΔAP ở nửa "+b;
  $('xval').textContent=fmt(d[m+'_'+a])+'%';
  $('yval').textContent=signed(d['delta_'+b]);
  $('yval').className=d['delta_'+b]>0?'plus':'minus';
  $('detail').textContent='Trên cả '+d.queries+' truy vấn của lớp này, AP trung bình từ '+fmt(d.fixed)+' lên '+fmt(d.trial)+' ('+signed(d.delta)+' điểm).';
  if(d.delta<0)$('detail').textContent=$('detail').textContent.replace(' lên ',' xuống ');
  document.querySelectorAll('circle').forEach((e,i)=>{e.classList.toggle('sel',i===index);e.setAttribute('r',i===index?9:6)});
}
function render(){
 const m=$('metric').value, a=$('fold').value, b=a==='A'?'B':'A', t=tests.find(r=>r.measure===m);
 $('ylabel').textContent='ΔAP trên nửa '+b+' (điểm)';
 $('rho').textContent='ρ = '+fmt(a==='A'?t.first_second:t.second_first,3);
 $('xlabel').textContent='Tỷ lệ ở nửa '+a+' (%) · '+$('metric').selectedOptions[0].textContent;
 $('aggregate').textContent='ρ trung bình '+fmt(t.mean,3)+'  ['+fmt(t.low_bonf2,3)+', '+fmt(t.high_bonf2,3)+']';
 $('cue').textContent='Khi cosine gần bằng nhau, tỷ lệ photo đúng có '+(m==='concentration'?'ít patch hiệu dụng ủng hộ hơn':'tổng đóng góp trái dấu lớn hơn')+' photo sai. Hòa tính một nửa. Khoảng đồng thời 95% cho hai phép đo, lấy mẫu lại theo lớp.';
 const w=Math.max(290,$('chart').clientWidth), h=w<=500?316:355;
 const X=x=>40+(x-30)*(w-60)/60,Y=y=>15+(10-y)*(h-49)/20;
 let s='<svg role="group" aria-label="Thay đổi AP theo từng lớp" viewBox="0 0 '+w+' '+h+'">';
 for(let x=30;x<=90;x+=10) s+='<line x1="'+X(x)+'" y1="15" x2="'+X(x)+'" y2="'+Y(-10)+'"/><text x="'+X(x)+'" y="'+(h-9)+'" text-anchor="middle">'+x+'</text>';
 for(let y=-10;y<=10;y+=5) s+='<line class="'+(y===0?'zero':'')+'" x1="40" x2="'+X(90)+'" y1="'+Y(y)+'" y2="'+Y(y)+'"/><text x="32" y="'+(Y(y)+5)+'" text-anchor="end">'+(y>0?'+':'')+y+'</text>';
 data.forEach(d=>{const x=d[m+'_'+a],y=d['delta_'+b],tit=d.label+' · '+fmt(x)+'% · ΔAP '+signed(y);
 s+='<circle fill="'+(y>0?'#097b72':'#c2552e')+'" r="6" tabindex="0" role="button" aria-label="'+tit+'" cx="'+X(x)+'" cy="'+Y(y)+'"><title>'+tit+'</title></circle>'});
 $('chart').innerHTML=s+'</svg>';
 document.querySelectorAll('circle').forEach((el,i)=>{
 ['focus','click','pointerenter'].forEach(e=>el.addEventListener(e,()=>choose(i)));
 el.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose(i)}};
 });choose(+$('pick').value)
}
$('pick').onchange=()=>choose(+$('pick').value);
$('metric').onchange=$('fold').onchange=render;
window.addEventListener('resize',render);render()
</script>
</html>"""


def records(name):
    with (DIR.parent / (name + ".csv")).open(encoding="utf8", newline="") as f:
        data = list(csv.DictReader(f))
    return json.dumps(
        [
            {k: (v if k in ("label", "measure") else float(v)) for k, v in row.items()}
            for row in data
        ],
        ensure_ascii=False,
        allow_nan=False,
    )


def build():
    html = HTML.replace("__DATA__", records("support-class-gain")).replace(
        "__TEST__", records("support-link")
    )
    (DIR.parent / "support.html").write_text(html + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    build()

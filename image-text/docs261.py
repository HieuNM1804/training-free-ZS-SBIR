import csv,pathlib
root=pathlib.Path(__file__).resolve().parent
for n in range(261,269):
 p=root/f'P{n}';f=p/'scores.csv';doc=(p/'plan.md').read_text(encoding='utf-8-sig').strip();lines=[doc,'','## Kết quả trên mẫu phát triển','','40 sketch mỗi lớp. Ext-1 dùng mAP toàn tập và P@100. Ext-2 dùng mAP@200 và P@200. Bootstrap 10.000 lượt theo lớp. Các dòng best chọn bằng nhãn sau truy hồi và chỉ là cận chẩn đoán.','']
 if f.exists():
  rows=list(csv.DictReader(f.open(encoding='utf8')));lines+=['| Split | Đọc | mAP | Δ | CI 95% |','|---|---|---:|---:|---:|']
  for r in rows:
   if 'group' in r and (r['group']!='all' or r['role'] not in ['Route','no1','no2','no10','word1','best10','best32']):continue
   lines.append(f"| {r['split']} | {r['role']} | {float(r['mAP']):.3f} | {float(r['delta']):+.3f} | [{float(r['lo']):+.3f}, {float(r['hi']):+.3f}] |")
  if len({r['split'] for r in rows})<2:lines+=['','Bảng tạm, còn thiếu một split.']
 else:lines+=['Chưa có dữ liệu hoàn chỉnh.']
 lines+=['','Bảng chi tiết gồm '+', '.join('['+a.name+']('+a.name+')' for a in sorted(p.glob('*.csv'))) +'.' if f.exists() else '']
 (p/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
f=root/'progress80.py';s=f.read_text(encoding='utf8').replace("(266,'axis')]","(266,'axis'),(267,'aligned')]");f.write_text(s,encoding='utf8')

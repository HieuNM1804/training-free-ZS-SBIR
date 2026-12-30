# P1102 · Vai trò mô tả hình dáng trong câu truy vấn

**Loại.** Sketch dùng `a drawing of an object shaped like a X.`. Đối chứng thay `shaped like` bằng `next to`. Giữ N49/F49, một từ điển, beta 90 và dot. Mẫu 300 / 252 sketch, toàn gallery, research.ipynb.

|Điều kiện|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|P376|75.185|80.057|
|DD|75.367|79.130|
|ShapeQ|72.890|79.403|
|NextQ|74.482|79.482|
|ShapeP|75.331|78.515|
|Both|71.213|76.185|
|NextBoth|72.877|75.824|

ShapeQ trừ Z với CI theo lớp 95% -0.548 [-3.939, 2.485] / +1.573 [-1.598, 4.946]

ShapeQ trừ P376 với CI theo lớp 95% -2.295 [-5.124, 0.176] / -0.655 [-4.062, 2.979]

ShapeQ trừ NextQ với CI theo lớp 95% -1.592 [-2.762, -0.417] / -0.079 [-2.273, 2.036]

Bootstrap 10.000 lượt seed 42. Hoán vị gallery có dao động hạng gần hòa, lệch metric tối đa 0,074 điểm. Chạy report.py ph1102a và rank_check.py. Không tuyên bố tăng mAP.

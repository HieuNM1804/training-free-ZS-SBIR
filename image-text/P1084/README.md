# P1084 | Chặn đường từ drawing vào token chỉ vật

**Loại.** Giữ nguyên câu và đường trực tiếp đến hậu tố. Mỗi tầng lấy trạng thái vị trí 5 từ luồng mà các vị trí 3–5 không thể đọc vị trí 2. N49/F49, beta 90, một từ điển. [Giả thuyết](plan.md), [mã](image/experiments/one_sketch/paths.py), [điểm](scores.csv), [CI](effects.csv). Pilot research.ipynb, 300 / 252 sketch, toàn gallery, mAP theo điểm phần trăm.

|Điều kiện|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|CLIP|31,40|38,54|
|FP|69,63|67,80|
|P376|75,18|80,06|
|DD|75,37|79,13|
|Chỉ sketch|75,28|79,51|
|Chỉ photo|75,20|79,39|
|Cả hai|75,17|79,22|
|Chặn of ở cả hai|75,06|79,71|

Cả hai trừ P376 là −0,01 [−0,51, 0,45] / −0,83 [−2,72, 0,56], bootstrap cụm lớp 10.000 lần seed 42. So với chặn of là +0,12 / −0,48. Không chứng minh được lợi ích của can thiệp hoặc phủ nhận vai trò toàn prompt. Kiểm tra hoán vị gallery có khác biệt hạng sát hòa, lệch score tối đa 1,87e−9, lệch metric tối đa 0,034 điểm phần trăm. 25 hàng gốc khớp V114. Chạy report.py ph1084a rồi rank_check.py.

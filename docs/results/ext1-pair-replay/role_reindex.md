# Vị trí patch ở sketch và photo ảnh hưởng đến thứ hạng khác nhau ra sao?

19/12/2026 · Chỉ Sketchy Ext‑1 phát triển · CLIP ViT‑B/32 · Kaggle T4 · `research/shared-competition-readout` trên `4922e206`. [Kế hoạch](role_reindex-plan.md) · [Tách 49 ô](../../../experiments/ext1_pair_replay/role_reindex.py) · [Theo nhóm vị trí](../../../experiments/ext1_pair_replay/role_reindexshell.py) · [Báo cáo CPU](../../../experiments/ext1_pair_replay/role_reindex_report.py) · [Bảng đầy đủ](role_reindex.txt) · [NPZ](role_reindex.npz) · [NPZ nhóm](role_reindexshell.npz).

## Can thiệp vào phép đọc R

Gọi O là giữ chỉ số patch gốc và X là sắp đồng thời từng cặp attention–value theo attention giảm dần riêng trong từng head sau 11 block đầu. Ký tự thứ nhất chỉ sketch và thứ hai chỉ photo. Với 49 ô, hạng 1 trong mọi head cùng đứng đầu dù có thể đến từ các patch khác nhau. Với 10 nhóm, chỉ các ô có cùng cặp độ lệch tuyệt đối tính từ tâm, cho phép đổi trục, mới được xếp chung. Không thay pixel hay đầu vào của ViT. Từng head giữ nguyên tổng có trọng số với sai số tối đa 2,67 × 10⁻¹⁵. [CLS không phân biệt được phép đổi chỉ số này](role_addressproof.md). R tính moment bậc hai sau khi gộp head theo địa chỉ nên có thể phân biệt.

Mỗi bảng dùng 14.179 truy vấn và 17.100 photo, giữ đầy đủ các bản trùng. Cột cuối đo xác suất photo dùng để vẽ thắng một photo nguồn khác cùng lớp, cân đều 100 nguồn mỗi lớp và các bản vẽ của từng nguồn. Chỉ tiêu này đo phân biệt trong lớp. Theo mAP chuẩn, mọi photo cùng lớp đều đúng.

| Cách xếp | Sketch / photo | mAP@all | mAP@200 | Thắng nguồn (%) |
|---|---|---:|---:|---:|
| Gốc | OO |72,526|78,559|62,376|
| 49 ô | OX |71,801|78,872|60,987|
| 49 ô | XX |71,315|78,424|61,414|
| 49 ô | XO |72,164|78,220|62,417|
| 10 nhóm | OX |72,250|78,614|61,869|
| 10 nhóm | XX |72,096|78,480|61,957|
| 10 nhóm | XO |72,367|78,400|62,370|

## Khôi phục địa chỉ gốc

Với chỉ số F, tác động photo là trung bình của F(XO) − F(XX) và F(OO) − F(OX). Đổi vai cho tác động sketch. Tổng bằng F(OO) − F(XX), chênh photo trừ sketch bằng F(XO) − F(OX). CI95 bootstrap ghép 25 lớp truy vấn, 5.000 lần seed 42, cố định gallery. Các giá trị là điểm tuyệt đối.

| Can thiệp | Khôi phục | mAP@all [CI95] | Thắng nguồn [CI95] |
|---|---|---:|---:|
| 49 ô | Cả hai |+1,211 [0,554, 1,905]|+0,962 [0,671, 1,247]|
| 49 ô | Photo |+0,787 [0,218, 1,469]|+1,196 [0,945, 1,454]|
| 49 ô | Sketch |+0,424 [0,032, 0,817]|−0,234 [−0,389, −0,103]|
| 49 ô | Photo trừ sketch |+0,363 [−0,397, 1,196]|+1,430 [1,134, 1,724]|
| 10 nhóm | Cả hai |+0,430 [0,141, 0,747]|+0,418 [0,283, 0,552]|
| 10 nhóm | Photo |+0,274 [0,049, 0,556]|+0,460 [0,332, 0,592]|
| 10 nhóm | Sketch |+0,156 [−0,009, 0,310]|−0,041 [−0,114, 0,026]|
| 10 nhóm | Photo trừ sketch |+0,118 [−0,156, 0,424]|+0,501 [0,342, 0,670]|

Khôi phục cả hai giúp mAP@all, kể cả khi giữ loại vị trí. Ở mAP@200, lần lượt +0,135 [−0,362, 0,563] và +0,079 [−0,137, 0,269]. Không đủ bằng chứng cho nhận định can thiệp photo tác động đến mAP nhiều hơn sketch. Với thắng nguồn, hiệu photo trừ sketch dương ở 25/25 và 24/25 lớp. Không thể chuyển các điểm phần trăm đó thành điểm mAP.

Sắp theo attention có thể làm thay đổi hai miền với cường độ khác nhau. Một photo cũng có thể được nhiều sketch ưu tiên bất kể nguồn. [Đối chứng ghép cặp](role_addresspair.md) kiểm tra hai khả năng này. Các can thiệp chỉ đo sự phụ thuộc của R vào cách gộp head. Không xác định nguyên nhân tại pixel là nền, chất liệu hay hình dạng, cũng không cung cấp một phương pháp truy hồi tốt hơn R.

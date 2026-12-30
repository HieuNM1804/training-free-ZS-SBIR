# P896–897 · Ảnh sai trùng giữa các lớp

Mẫu phát triển P871 gồm 1.000 / 840 sketch, đủ gallery. 54 cấu hình mỗi split. Chọn hai lớp khác nhau và một sketch mỗi lớp. H là số ảnh trùng kỳ vọng giữa hai danh sách 200 photo sai đầu tiên, có thể nằm ngoài top 200 thực tế. Đây là hậu kiểm. Cố định photo F49, chỉ đổi sketch N50 sang N49 ở block cuối. Với text, dùng drawing hai phía, β=90, từng từ điển riêng. Bootstrap ghép lớp 10.000 seed 42, cố định gallery.

|Không gian|ΔH Ext-1|ΔH Ext-2|
|---|---:|---:|
|Cosine ảnh|−23,35|−24,71|
|601|+0,25|+0,53|
|32.875|−1,76|−1,14|
|32.875 trừ 601|−2,01 [−3,48, −0,95]|−1,68 [−2,39, −1,05]|

Không qua giả thuyết H giảm mạnh hơn visual. Ext-2 qua 32.875 có ΔmAP −0,51 [−1,91, +0,85]. Giảm H chưa bảo đảm tăng AP. H không cho biết ảnh nào có hại. P897 dùng điểm thô để giảm hòa hạng ở danh sách ảnh sai. AP và ảnh sai chung trong top 200 thật khớp P896. [Thiết kế](plan.md) · [Bảng KD](effects.csv) · [Đối chứng hòa](effects897.csv).
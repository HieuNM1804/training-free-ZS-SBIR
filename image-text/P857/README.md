# P857–859 · Khi mô tả chi tiết làm hai lớp cùng tăng xác suất

[Thiết kế](plan.md) · [Câu](words.json) · [Điểm](results.csv) · [Kiểm tra](replay.csv) · [Theo dấu](bins858.csv) · [Ảnh hưởng từng lớp](flows858.csv) · [AUC](auc859.csv)

Chẩn đoán trên 601 tên, không dùng cho mục tiêu 80. Mỗi lượt đổi một câu. Chấm cả 14.179 / 12.694 truy vấn và đủ gallery. CLIP B/32, natural49 ở sketch, DD ở photo, β 90. Câu mới dài 12–14 token trước ký hiệu đầu và cuối. AP mặc định và các câu lặp ở P852, P853, P856 khớp từng truy vấn. Bootstrap 10.000 lần seed 42, chưa hiệu chỉnh nhiều so sánh.

|Chỉ sửa sketch|AP lớp cũ|AP lớp mới|Δ mAP toàn tập|
|---|---:|---:|---:|
|parrot, is a bird|87,27|90,25|−0,024|
|snail, has a spiral shell|81,62|71,98|−0,204|
|snail, moves very slowly|81,62|77,70|−0,072|
|snail, has two feelers|81,62|78,23|−0,082|
|window, has glass panes|79,73|86,99|−0,050|

Ốc sên có 229 truy vấn tăng xác suất, AP từ 96,21 lên 96,89. 361 truy vấn còn lại giảm từ 72,36 xuống 56,17. Hai nhóm đóng góp +0,26 và −9,90 điểm AP lớp. Đây là phân nhóm hậu kiểm. Không có mô tả nào thử ở đây thắng câu ngắn cho lớp này.

Trên Ext‑2, glass panes làm lớp window đóng góp thêm 0,317 điểm vào mAP. Riêng door mất 0,319. Window đứng đầu trên 303 → 373 sketch window và 68 → 109 sketch door. AUC window so với door 78,11 → 78,72%, Δ +0,62 [−0,06, 1,27] điểm phần trăm. AUC với tất cả lớp khác tăng +0,154 [0,073, 0,245]. Lấy mẫu lại nguồn trong từng lớp, giữ nguyên số nguồn. Lớp đối chứng được chọn từ P858. Chưa chứng minh tăng tách lớp khó.

Tái lập bằng report.py, report858.py và report859.py từ thư mục này. Mã GPU dùng cache P630 và setup của P852.

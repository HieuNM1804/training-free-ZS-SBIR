# P867 · Điều gì trong Route phụ thuộc vào từ điển?

[Thiết kế](plan.md) · [18 ô](cells.csv) · [CI](effects.csv) · [Xác minh](manifest.json). Đối chứng mới ở mẫu P630 gồm 1.000 và 840 sketch, đủ 17.100 và 12.552 photo. Mẫu câu drawing ở cả hai phía, khác P866. Đánh giá riêng từng từ điển. β 90, KD-SBIR, bootstrap ghép lớp 10.000 seed 42. Sai khác mAP với DD và P376 trên mẫu dưới 0,00014 điểm. Một truy vấn lệch đến 0,138 điểm AP do số học giữa các lần tính. Sai số KD trên các dòng kiểm tra ≤ 1,8×10⁻⁷ theo thang 0–1.

Mỗi ô sau là chênh hiệu ứng của can thiệp khi chuyển từ 601 sang 32.875, tính bằng điểm mAP. Cùng thay ở cả hai phía, giữ residual CLS và MLP. N50 là CLS chuẩn, N49 loại CLS khỏi khóa và giá trị của lượt đọc CLS cuối, F49 thay thêm query bằng prefix cố định.

|Can thiệp|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|N50 → N49|+2,58 [0,99, 4,37]|+4,11 [0,60, 8,00]|
|N49 → F49|+0,68 [−0,78, 1,97]|+1,15 [−0,39, 2,87]|
|N50 → F49|+3,26 [1,16, 5,28]|+5,27 [0,75, 10,17]|

Không đạt tiêu chuẩn quy hiệu ứng cho query cố định. So trực tiếp bước thứ hai trừ bước đầu cho −1,91 [−4,51, −0,03] và −2,96 [−6,40, 0,02]. Thứ tự can thiệp cố định, chưa đo đường qua F50. Không suy ra tất cả CLS có hại. Ext‑2, N50 → N49 tăng 1,57 điểm với 32.875 và giảm 2,55 với 601. Có thể do chuyển khối lượng attention sang patch, bỏ giá trị CLS, hoặc cả hai. Đây là chẩn đoán trên mẫu, không tính vào goal.

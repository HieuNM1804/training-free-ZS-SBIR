# Ảnh tham chiếu chung chưa khôi phục được thứ tự từ

Chấm đủ 14.179 sketch trên 17.100 ảnh ở Ext-1 và 12.694 sketch trên 12.552 ảnh ở Ext-2. Sáu báo cáo ghi tổng cộng 967.428 lượt đọc ảnh ghép thật bằng OpenAI CLIP ViT-B/32 trên Kaggle L4. Seed 42. Hai lượt nhìn của truy vấn, 601 từ, hai template và evaluator KD-SBIR giống Semantic. Kiểm tra từng sketch khớp đúng mốc Semantic lưu trước.

| Phép đọc | Tỷ lệ sketch trong ảnh trộn | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 |
|---|---:|---:|---:|
| Semantic | | 75,34 / 77,10 | 72,67 / 71,10 |
| Chọn một ảnh, giải mã lại vector | 50% | 69,32 / 69,28 | 63,48 / 62,82 |
| Chọn tham chiếu ở nửa gallery đối diện, giải mã lại vector | 50% | 68,43 / 70,65 | 65,29 / 63,97 |
| Tham chiếu ngẫu nhiên ở nửa đối diện | 50% | 67,37 / 69,32 | 64,72 / 63,35 |
| Tham chiếu thiết kế ở nửa đối diện, giải mã lại vector | 75% | 72,34 / 74,34 | 69,53 / 67,98 |
| Cùng cách đọc | 87,5% | 73,47 / 75,42 | 70,66 / 69,19 |
| Chỉ sửa tỷ lệ bảy từ, tham chiếu ở nửa đối diện | 87,5% | 74,08 / 76,14 | 71,63 / 70,01 |

Ở tỷ lệ 50% đã định trước, mức thay đổi mAP của phép đọc chéo so với Semantic là −6,91 [−8,72, −5,09] và −7,38 [−10,75, −4,22] điểm. Lợi thế của ảnh thiết kế so với ảnh ngẫu nhiên là +1,06 [−0,02, +2,47] và +0,57 [−0,80, +1,94]. Khoảng 95% bootstrap theo lớp. Khi giảm mức can thiệp, mAP quay về gần baseline trên cả hai split. Hai tỷ lệ sau là thăm dò. Dừng nhánh này ở Sketchy.

Phép trừ phần đáp ứng của ảnh tham chiếu kế thừa MI-O. Giả thuyết riêng là chọn một ngữ cảnh chung cho bảy cách hiểu của sketch sẽ giúp đọc lại quan hệ của các từ. Lợi thế truy hồi so với ngân sách ảnh ngẫu nhiên còn nhỏ, còn khoảng cách với Semantic lớn. [Giao thức, công thức và paper nguồn](protocol.md) · [12 tệp kết quả và checksum](rival-real-full-kd.zip)

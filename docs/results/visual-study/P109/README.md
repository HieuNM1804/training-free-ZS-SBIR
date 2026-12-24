# P109 · CLS làm tăng tổn thất khi tự chọn patch

**Bác giả thuyết MLP cuối là nguồn chính.** Giữ 49 patch, đóng băng CLIP ViT-B/32, đo cùng 14.179 sketch và 17.100 photo Ext-1. Thay query tự nhiên bằng query từ CLS đầu vào tăng 5,420 điểm khi đọc thông điệp patch và 11,101 điểm ở CLS cuối sau loại self. Chênh lệch 5,681 [4,425 · 7,018] cùng dấu ở cả 25 lớp. Đây là hiệu tương tác, không cộng vào điểm FP.

| Thao tác | ΔmAP [CI95] | Cặp sửa / hỏng | Đúng vào / ra 200 |
|---|---:|---:|---:|
| FP so CLIP | +38.998 [34.413 · 43.853] | 26,624,417,959 / 3,169,101,312 | 1,405,268 / 440,719 |
| Cố định riêng sketch | +3.131 [1.614 · 4.842] | 2,118,665,210 / 971,904,445 | 246,667 / 190,928 |
| Cố định riêng photo | +2.922 [1.573 · 4.270] | 2,767,068,954 / 1,469,340,956 | 393,189 / 348,219 |
| Cộng CLS, query tự nhiên | -7.721 [-10.747 · -4.864] | 3,660,273,432 / 6,968,615,073 | 423,452 / 609,282 |
| Cộng CLS, query cố định | -3.972 [-6.423 · -1.735] | 2,723,969,042 / 4,487,336,250 | 415,796 / 496,853 |

Hai hàng cố định từng miền dùng NP làm mốc. FP đạt 69,159 mAP@all và 77,421 mAP@200. Trong cách phân rã đã khóa, cộng CLS giải thích 3,749 [2,557 · 5,152] điểm tương tác, MLP 1,000, beta 1,305, bias attention −0,373. Hiệu CLS dương ở 23 lớp. Hiệu tương tác CLS trên tỷ lệ cặp đúng là +1,030 điểm phần trăm, còn biên cosine thô giảm 0,00926. Khoảng cách trung bình và thứ tự có thể đi ngược nhau. Chưa tách được hướng CLS khỏi độ lớn của nó. Cần đối chứng cùng norm ở từng phía.

T4 Kaggle offline. Bootstrap 10.000 lần theo lớp, seed 42. Hai lượt chẵn lẻ khớp toàn bộ 142 đoạn. Sáu cấu hình lặp lại khớp P108. Probe Pfix đổi hai vị trí hòa ngoài 200 khi đảo gallery. Giữ ở mức chẩn đoán. Chưa mở Ext-2 và TU.

[Kế hoạch](plan.md) · Mã khóa (tệp cục bộ) · [16 cấu hình](metrics.csv) · [Cặp và CI](paired.json) · Phân rã (tệp cục bộ) · [Kiểm tra](validation.json) · [Điều kiện loại](gates.json)

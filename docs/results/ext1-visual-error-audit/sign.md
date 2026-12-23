# Dấu âm giữa CLS và patch đã có trước khi vào block 11

Trong cùng một sketch, cosine thô của CLS với các patch chuyển từ +0,242 thành −0,245 khi áp dụng hệ số và bias của LayerNorm, rồi trở lại +0,235 sau phép chiếu đầu ra. **Độ đồng thuận theo lớp giữa CLS của sketch và patch của photo lại âm ở cả năm bước.** Tại bước chiếu value, độ đồng thuận giảm thêm 0,045 [0,027, 0,061]. Không thể quy điểm khởi phát dấu âm của sự liên hệ theo lớp cho LayerNorm 11.

[Giao thức](sign-protocol.md) · [Tái lập](reproduce-sign.md) · [40 phép so theo lớp](sign.csv) · [Cosine thô](sign-within.csv) · [22 khoảng đồng thời](sign-intervals.csv)

## Hai câu hỏi cho hai đại lượng khác nhau

Cosine thô lấy trung bình 49 phép so giữa CLS và từng patch của chính ảnh đó. Hệ số r dưới đây dùng khác miền, tách nguồn, trừ trung bình và đo sự đồng biến giữa các lớp. Một phía là CLS từng ảnh, phía còn lại là trung bình 49 patch của 50 nguồn khác cùng lớp. Đảo vai hai miền chỉ là thay chiều phép đo biểu diễn. Không chạy thêm một bài toán truy hồi.

| Trạng thái trước softmax | Cosine trong sketch | Cosine trong photo nguồn | r từ CLS sketch tới patch photo | r từ CLS photo tới patch sketch |
|---|---:|---:|---:|---:|
| X đầu vào block 11 | +0,241 | +0,074 | −0,0334 | −0,0572 |
| D chuẩn hóa theo kênh | +0,242 | +0,075 | −0,0322 | −0,0602 |
| H sau hệ số và bias LayerNorm | −0,245 | −0,182 | −0,0343 | −0,0624 |
| V sau chiếu value | −0,249 | −0,236 | −0,0790 | −0,1523 |
| T sau chiếu ra | +0,235 | +0,082 | −0,0866 | −0,1580 |

Ở X, khoảng r hai chiều lần lượt là [−0,0445, −0,0204] và [−0,0724, −0,0401]. Hiệu V trừ H ở chiều còn lại là −0,0899 [−0,1026, −0,0725]. Ngoài V trừ H, mọi khoảng của ba thay đổi liên tiếp còn lại đều chứa 0. Với r, vector bias chung sau một phép biến đổi affine bị triệt tiêu khi trừ trung bình. Ma trận chiếu vẫn thay đổi trọng số của các hướng trong tích vô hướng.

## Phân biệt vai trò token

| Đối tác ở T | Sketch → photo | Photo → sketch |
|---|---:|---:|
| CLS với CLS | +0,1683 [+0,1128, +0,2158] | +0,1860 [+0,1308, +0,2279] |
| Patch với patch | +0,3669 [+0,2852, +0,4263] | +0,3763 [+0,3037, +0,4306] |
| CLS với patch | −0,0866 [−0,1095, −0,0570] | −0,1580 [−0,1835, −0,1246] |

Các khoảng đồng thời 95% dùng 50.000 bootstrap ghép theo 25 lớp, seed 42, Bonferroni cho 22 phép đo. Số liệu ở photo trong bài đo hình học dùng các photo nguồn với mỗi nguồn cùng trọng số. Đã kiểm tra đầu đọc chuẩn trên cả 17.100 photo và 14.179 sketch. Hệ số không nhất thiết bằng nhau khi đảo chiều vì một phía dùng năng lượng của từng ảnh và phía còn lại dùng trung bình lớp từ nguồn khác.

[Marouani và cộng sự](https://arxiv.org/abs/2602.08626) đã phân tích cách LayerNorm làm thay đổi quan hệ trong cùng ảnh. [SegEarth-OV](https://arxiv.org/abs/2410.01768) trừ CLS trong phân đoạn. Phát hiện cần tách riêng ở đây là sự khác nhau giữa dấu thô và dấu của phần đồng biến theo lớp giữa hai miền. Bảng T đo value của từng nguồn sau khi chiếu tuyến tính, trước khi tổng hợp bằng attention. Không đủ căn cứ khẳng định mọi head hay từng cặp ảnh đều có cùng dấu, hoặc việc đổi dấu sẽ làm AP tăng. Cần can thiệp trực tiếp và có đối chứng.

[Phân tích trước về ô phẳng](canvas.md) · [Bản kê](sign-sha256.txt)

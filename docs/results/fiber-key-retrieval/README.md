# Tra khóa MLP bằng hướng đầu ra của chính ảnh

Pilot 800 / 672 sketch và toàn bộ 17.100 / 12.552 photo trên Sketchy. B1 dùng 601 từ Open Images, β = 10 ở phân bố từ và β = 30 ở vector text. Cùng CLIP ViT-B/32, seed 42, hai T4. Nhánh `research/fiber-key-retrieval` kế thừa commit `d720222`.

Giả thuyết xuất phát từ cách đọc MLP như một bộ nhớ. Mỗi hàng của ma trận vào là một khóa, mỗi cột của ma trận ra là một giá trị. Thí nghiệm chiếu giá trị qua gain của LayerNorm và phép chiếu thị giác. Dùng cosine với CLS, vector patch hoặc text của chính ảnh để tra hướng tổng hợp từ khóa. Sau đó xoay theo hướng này với đúng độ dịch chuyển của phép xoay về CLS trên từng ảnh và giữ hai phép đọc trực tiếp cố định. Đối chứng dịch vòng 971 khóa. Việc dùng giá trị để tra ngược khóa trong CLIP là giả thuyết chuyển giao ở đây. [Geva và cộng sự, EMNLP 2021](https://aclanthology.org/2021.emnlp-main.446/) · [Mã](../../../tf_sbir/fiber_key_retrieval.py)

| Cập nhật hai phía | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| Trước can thiệp | 75,792 | 75,365 |
| Hướng CLS của chính ảnh | **76,004** | **75,752** |
| Tra bằng CLS | 75,852 | 75,328 |
| Tra bằng CLS, tráo khóa | 75,753 | 75,570 |
| Tra bằng patch | 75,743 | 74,841 |
| Tra bằng patch, tráo khóa | 75,765 | 75,432 |
| Tra bằng text | 75,890 | 75,339 |
| Tra bằng text, tráo khóa | 75,648 | 75,526 |

Cả ba cách tra đều thấp hơn đối chứng tráo khóa tương ứng trên Ext-2. Điểm cosine trực tiếp của embedding sau khi tra bằng patch tăng từ 30,20 / 36,11 lên 33,62 / 37,62. Mức tăng này đi kèm điểm truy hồi kết hợp giảm. Các kết quả không đủ để chọn hướng tra khóa làm phương pháp chính. [Chi tiết Ext-1](results/memory-sketchy_1.json) · [Chi tiết Ext-2](results/memory-sketchy_2.json)

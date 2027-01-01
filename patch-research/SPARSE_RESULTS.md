# Thu gọn một phía và ảnh hưởng của hòa điểm

[Thiết kế](SPARSE_PROTOCOL.md) · [Mã](patchstudy/sparse_test.py) · [Ext-1](patchstudy/sparse_test_1.json) · [Ext-2](patchstudy/sparse_test_2.json)

**Giữ đầy đủ phân bố của một sketch, thu gọn photo.** Top 16 từ của một photo chỉ chiếm 34,41% / 31,75% tổng xác suất. Dùng lại 16 xác suất sau khi chuẩn hóa về tổng 1 đạt 75,76 / 73,85. Chỉ giữ thứ tự ID và dùng nghịch đảo hạng cũng đã đạt 74,60 / 71,92. Đây là mốc đối chứng. Xếp cả hai phía bằng cùng danh sách ngắn bị tác động bởi hòa điểm.

| Số từ | Chỉ cắt photo | Cắt photo rồi chuẩn hóa | ID photo theo hạng | Chỉ cắt sketch | Cắt cả hai |
|---|---:|---:|---:|---:|---:|
| 1 | 66,82 / 75,42 | 69,35 / 72,36 | 69,35 / 72,34 | 62,73 / 58,57 | 18,11 / 40,81 |
| 4 | 71,88 / 76,05 | 73,82 / 73,27 | 72,98 / 72,35 | 69,09 / 66,02 | 43,07 / 62,70 |
| 16 | 74,13 / 75,86 | 75,76 / 73,85 | 74,60 / 71,92 | 73,36 / 70,50 | 66,15 / 70,37 |
| 64 | 75,15 / 75,56 | 76,41 / 74,26 | 75,03 / 71,71 | 75,61 / 73,20 | 73,88 / 73,20 |
| 256 | 75,73 / 75,42 | 76,65 / 74,68 | 75,20 / 71,63 | 76,58 / 74,87 | 76,08 / 74,90 |

Mỗi ô là mAP@all Ext-1 / mAP@200 Ext-2. FP đạt 69,16 / 64,69. P376 đầy đủ đạt 76,44 / 75,32. So với P376, bản chuẩn hóa 16 từ mất 0,68 [−0,05, 1,39] / 1,48 [0,03, 2,87] điểm. Bản giữ khối lượng gốc 16 từ thay đổi −2,31 [−3,50, −1,29] / +0,54 [0,13, 0,95]. Bằng chứng hiện có không cho thấy cùng một cách chuẩn hóa luôn tối ưu.

## Kiểm tra thứ hạng

Khi chỉ giữ 16 từ trên cả hai ảnh, tỷ lệ điểm 0 là 95,65% và 94,29%. Nếu dùng thứ tự gốc khi hòa, mAP thành 67,64 / 71,37, cao hơn 1,49 / 1,00. Ở 1 từ mỗi phía, chênh do hòa đạt 5,67 / 10,29. Bảng chính dùng hoán vị cố định seed 42 độc lập với nhãn rồi sắp ổn định. Với một từ photo, hai cách cho trọng số 1 hoặc chia chính xác suất cho nó tương đương về toán học. Trên GPU, phép nhân rồi chia cho xác suất có thể phá hòa ở vài chữ số cuối, chênh nhỏ mang tính số học. Cần kiểm tra chỉ mục thực và hạng hòa riêng ở bước sau.

## Chi phí và giới hạn

16 ID uint16 cần 32 byte mỗi photo, thêm một hệ số float16 cho từng ID cần tổng cộng 64 byte. Vector CLIP 512 chiều float16 cần 1.024 byte. Đây là dung lượng lý thuyết của phần theo ảnh. Mã chẩn đoán dùng phép nhân đặc với phần tử 0 và float64. Chưa tính chi phí chung của từ điển, CLIP, metadata, tốc độ và sai số lượng tử. Các phép cắt chưa đủ để tuyên bố đóng góp mới.

Nhánh research/sketch-sparse-photo, giao thức 177c4eb4, mã da4d6e0f. Colab NVIDIA A100-SXM4-40GB qua training-free.ipynb, 512 truy vấn độc lập mỗi lô. Dùng [các bước tạo đầu vào](WORD_GEOMETRY_RESULTS.md), sau đó chạy python -Bu "$code/sparse_test.py". Khoảng 95% bootstrap theo lớp, 10.000 lần seed 42. Hai split dùng phát triển, chưa dùng TU-Berlin.

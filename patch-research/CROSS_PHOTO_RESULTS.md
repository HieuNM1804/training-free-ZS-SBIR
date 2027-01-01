# Hai điều kiện đủ điểm nhưng chưa đủ bằng chứng cho cơ chế

[Giao thức](CROSS_PHOTO_PROTOCOL.md) · [Mã](patchstudy/cross_photo.py) · [Ext-1](patchstudy/cross_photo_1.json) · [Ext-2](patchstudy/cross_photo_2.json)

**Dừng cách xác nhận bằng ảnh lân cận.** Chênh mAP so với FP là +7,68 [4,41, 10,76] và +5,73 [0,73, 10,26]. Khi tính tín hiệu xác nhận ngay trên cùng photo, cách dùng lân cận thua 1,65 và 0,93 điểm. Khoảng 95% của hiệu phương pháp trừ xác nhận cùng ảnh là [−3,27, −0,34] và [−2,03, 0,17]. Không có lợi thế nhất quán so với tráo cặp.

| Điều kiện | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| FP | 69,16 | 64,69 |
| Mở rộng FP ban đầu | 78,67 | 69,25 |
| Mở rộng FP chuẩn hóa hai phía | 78,92 | 69,11 |
| Chỉ đường biên rồi lấy tâm RGB | 68,57 | 65,24 |
| Cộng điểm chuẩn hóa | 59,41 | 68,48 |
| Cộng trước khi lấy nhóm | 77,03 | 69,23 |
| Cộng hai tâm | 77,93 | 69,48 |
| Xác nhận trên cùng photo | 78,50 | 71,35 |
| Xác nhận bằng kênh gốc trên lân cận | 75,47 | 67,70 |
| Tráo ghép đường biên | 78,11 | 69,79 |
| Cộng hai kênh trên lân cận | 73,90 | 69,86 |
| Như trên, sau đó mở rộng | 74,77 | 68,84 |
| Xác nhận chéo trên lân cận | 76,84 | 70,42 |

P@100 và P@200 của hàng cuối là 77,69 và 68,95. Ở nhóm khó của FP, mAP hàng cuối là 23,82 và 24,24, thấp hơn cộng hai tâm 24,75 và 26,40. Mức tăng so với FP chưa thể quy cho việc tìm bằng chứng trên các ảnh khác nhau. Xác nhận cùng ảnh cũng kém mở rộng FP trên Ext-1. Dữ liệu dùng phát triển, chưa có cấu hình được chọn cho TU-Berlin.

Nhánh research/sketch-cross-photo, Colab A100-SXM4-40GB, training-free.ipynb. Dùng cùng các tệp gallery_fp, ce_tokens, ce_native và [shape_bank](SHAPE_RESULTS.md). Giao thức 0e8aac1c, mã 4691431b. Chạy python -Bu "$code/cross_photo.py" trong thư mục đầu ra. GPU tính trên lô 256 truy vấn độc lập, dùng phép nhân ma trận cho 200 láng giềng CLS, xếp hạng ổn định, bootstrap theo lớp 10.000 lần seed 42. Đây là điểm sàng lọc chưa đối chiếu TorchMetrics.

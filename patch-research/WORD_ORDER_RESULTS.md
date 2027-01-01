# Từ nào đứng cao quan trọng hơn độ nhọn của phân bố

[Thiết kế](WORD_ORDER_PROTOCOL.md) · [Mã](patchstudy/word_order.py) · [Ext-1](patchstudy/word_order_1.json) · [Ext-2](patchstudy/word_order_2.json)

Với phép trộn bảo toàn moment ở seed 42, giữ thứ tự từ thật rồi thay cả hai dãy xác suất bằng dãy của đối chứng giữ 89,64% / 84,18% khoảng cách mAP từ đối chứng tới P376. Nếu chỉ giữ dãy xác suất thật, mAP giảm thêm so với chính đối chứng. Thay thứ tự trong cùng ảnh đồng thời thay từ nào được cả sketch và photo ưu tiên. Phép đo không chứng minh các tên đứng đầu luôn là đúng lớp.

| Thứ tự hai phía | Xác suất theo hạng sketch | Xác suất theo hạng photo | Ext-1 | Ext-2 |
|---|---|---|---:|---:|
| Thật | Thật | Thật | 76,44 | 75,32 |
| Thật | Trộn | Thật | 74,27 | 75,57 |
| Thật | Thật | Trộn | 73,76 | 69,53 |
| Thật | Trộn | Trộn | 71,54 | 69,10 |
| Thật | Phân vị chuẩn | Phân vị chuẩn | 72,77 | 70,62 |
| Thật | Nghịch đảo hạng | Nghịch đảo hạng | 74,74 | 70,77 |
| Trộn | Thật | Thật | 18,08 | 24,31 |
| Trộn | Trộn | Trộn | 29,17 | 35,97 |

Chênh giữa giữ thứ tự thật và chỉ giữ dãy xác suất thật là +53,46 [49,42, 57,58] / +44,79 [35,97, 53,56]. Riêng thay dãy xác suất của photo làm mất 2,69 [1,44, 4,06] và 5,79 [3,25, 8,46]. Thay ở sketch mất 2,17 [1,17, 3,34] ở Ext-1, trong khi ở Ext-2 mức mất là −0,24 [−0,98, 0,53]. Hai miền có thể khác nhau về tác dụng của độ tập trung xác suất. Tính nghịch đảo hạng cho cả hai phía đã đạt mức tăng trên 5 so với FP, nhưng thấp hơn P376 trên cả hai. Không lấy ngưỡng điểm này làm căn cứ nhận tính mới.

Tỷ phần giữ được bằng (RM_RM − MM_MM)/(RR_RR − MM_MM) trên mAP trung bình. R là từ thật, M là trộn. Hai ký hiệu trong mỗi miền chỉ thứ tự rồi đến độ lớn. Các hàng chi tiết trong JSON gồm cả phép đổi thứ tự một phía. Nhánh research/sketch-word-geometry, giao thức 8ff27977, mã 41f537d3. Trên training-free.ipynb, Colab A100-SXM4-40GB, dùng đúng đầu vào của [thí nghiệm trước](WORD_GEOMETRY_RESULTS.md), chạy python -Bu "$code/word_order.py". Nhân phân bố float64, kiểm tra hai đầu mút, mỗi lô 384 truy vấn độc lập. Khoảng 95% bootstrap theo lớp seed 42. Đây là số liệu phát triển, không dùng TU-Berlin.

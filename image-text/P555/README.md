# P555 · Chọn attention theo sketch có tốt hơn chọn ngẫu nhiên?

Hậu kiểm P554 và P539 trên cùng 1.000 / 840 sketch, beta 90, toàn bộ photo DD. Lấy kỳ vọng AP chính xác theo lựa chọn đều trong 32 cách đọc riêng lẻ. Đối chứng ghép cùng lớp lấy hạng đề xuất mà mỗi sketch khác cùng lớp đã chọn, rồi áp dụng hạng đó cho sketch hiện tại. Chỉ dùng nhãn để phân tích. Không trộn điểm hoặc tạo vector mới. Các khoảng tin cậy dùng bootstrap ghép cặp theo lớp, seed 42, 10.000 lượt.

| Chọn một cách đọc | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| Đều trong 32 | 62,188 | 61,299 |
| Từ có hạng DD đầu tiên | 69,947 | 67,458 |
| CLS gốc P554 | 71,684 | 69,803 |
| So với DD bằng KL P538 | 74,092 | 71,357 |
| DD không đổi attention | 76,423 | 74,508 |

P554 hơn chọn đều +9,496 [6,546, 12,718] / +8,504 [6,251, 10,944]. Khi giữ phân bố hạng cùng lớp nhưng đổi sketch, lợi thế của P554 là +9,297 / +8,274. Có tín hiệu riêng của sketch trong lựa chọn. Tuy vậy hai bộ chọn đều kém DD. Ngay cả trần cho phép lấy AP tốt hơn giữa DD và P554 trên từng sketch cũng chỉ 78,534 / 78,730 (xem P554/loss.csv). Giới hạn này chỉ áp dụng cho cặp đầu ra đó trên mẫu, không giới hạn toàn bộ 32 cách đọc. Chạy report.py sau P539 và P554.

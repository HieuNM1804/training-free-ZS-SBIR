# Chọn query text dựa trên khả năng truy hồi caption công khai

Phương pháp suy ra tám khái niệm chi tiết từ sketch. Mỗi khái niệm xác định một tác vụ truy hồi caption có nhắc đến nó. Trong số query baseline và 601 query từ đơn, chỉ một từ có AP ít nhất bằng baseline trên cả tám tác vụ mới được xét thay thế. Chọn query có AP kỳ vọng lớn nhất rồi tính cosine trực tiếp với RGB gốc. Kho text cố định có 49.401 caption và 2.988 khái niệm. Bộ lọc dùng cụm từ nguyên vẹn, chữ thường và dạng thêm “s” ở cuối.

| Benchmark | Sketch | RGB | mAP (%) | Δ mAP (điểm) | Precision (%) | Sketch được đổi query |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sketchy-Ext-1 | 14,179 | 17,100 | 66.518 | -0.134 | 70.869 | 78 |
| Sketchy-Ext-2 | 12,694 | 12,552 | 68.216 | -0.228 | 66.549 | 128 |
| TU-Berlin-Ext | 2,130 | 27,262 | 68.193 | +0.127 | 73.014 | 35 |

Dùng mAP@all, P@100 trên Sketchy-Ext-1 và TU-Berlin-Ext. Sketchy-Ext-2 dùng mAP@200, P@200. Đã gọi trực tiếp evaluator KD-SBIR cho toàn bộ query của phương pháp và tái lập từng AP, precision của baseline β = 30, k = 8. Cấu hình được khóa ở commit `914129b` trước khi chấm. Các split đã từng được khảo sát. [Đối chiếu kết quả](validation.json)

## Phép thử cơ chế

Khi so cùng một cặp từ giữa các sketch cần hai lựa chọn trái nhau, AUC của AP ước lượng từ caption là **0.653 / 0.620 / 0.692**, còn AUC của điểm sketch baseline là **0.700 / 0.695 / 0.726**. Caption có thông tin về lựa chọn từ, nhưng việc đảm bảo AP trên cả tám cách diễn giải chỉ đổi query ở **78 / 128 / 35** sketch. Bỏ điều kiện này cho mAP **44.513 / 43.593 / 46.454%**. Kết quả bác bỏ việc dùng riêng AP trên caption làm tiêu chuẩn thay query RGB cho cả ba bộ.

Có **5 / 3 / 6** lớp unseen có tên trùng chính xác một tác vụ công khai đủ điều kiện. Trên tập con đó, khi cung cấp đúng tên tác vụ sau inference, từ đơn do AP caption chọn đạt AP thật trung bình **67.410 / 85.733 / 64.024%**. Phép chọn có nhãn này giúp phân biệt lỗi suy ra tác vụ và lỗi chuyển từ caption sang RGB. [Sketchy-Ext-1](sketchy_1.json) · [Sketchy-Ext-2](sketchy_2.json) · [TU-Berlin-Ext](tuberlin.json)

[Giao thức, nguồn và đối chứng](../../../experiments/text_retrieval_utility/protocol.md) · [Mã chọn query](../../../experiments/text_retrieval_utility/selector.py)

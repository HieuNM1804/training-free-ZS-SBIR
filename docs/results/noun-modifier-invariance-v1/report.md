# Loại biến thiên giữa các cụm cùng danh từ ở đầu vào sketch

Trong 19.399 tên Open Images ngoài 601 từ baseline có 1.959 cụm kết thúc bằng một danh từ thô. Với 209 danh từ có ít nhất hai biến thể phân biệt được, ta xác định các hướng thay đổi giữa các cụm trong cùng họ. Khi chấm sketch cho một danh từ, ta loại các hướng ấy, hiệu chỉnh theo số chiều bị loại, rồi lấy tám danh từ và tạo query text hoàn toàn như baseline. RGB dùng embedding gốc. Quy tắc được khóa ở commit `113db36`. [Công thức, prior art và đối chứng](../../../experiments/noun_modifier_invariance/protocol.md)

| Benchmark | Sketch | RGB | mAP (%) | Δ mAP (điểm) | Precision (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sketchy-Ext-1 | 14179 | 17100 | 66.641 | -0.011 | 71.010 |
| Sketchy-Ext-2 | 12694 | 12552 | 68.450 | +0.007 | 66.790 |
| TU-Berlin-Ext | 2130 | 27262 | 68.086 | +0.021 | 72.802 |

Mốc so là baseline β = 30, k = 8, 601 danh từ. Ext-1 và TU dùng mAP@all, P@100. Ext-2 dùng mAP@200, P@200. Cả ba split đã được khảo sát. Đã đối chiếu từng AP, precision của baseline và chạy trực tiếp evaluator KD-SBIR cho phương pháp mới. [Kiểm chứng độc lập](validation.json)

Đối chứng quay ngẫu nhiên không gian đúng danh từ, giữ nguyên số chiều và hướng của danh từ, đạt mAP **66.644 / 68.452 / 68.104%**. Chẩn đoán dùng nhãn để chọn giữa baseline và phương pháp theo từng sketch cũng chỉ có thể tăng **0.059 / 0.091 / 0.070 điểm**. Giới hạn này áp dụng đúng hai bảng xếp hạng đã chạy. Bằng chứng không ủng hộ dùng phép chiếu này làm đóng góp chính.

Trên **240 / 199 / 152** sketch thuộc **11 / 8 / 8** lớp có họ từ đủ lớn, mức năng lượng vượt đối chứng khác danh từ đối với chênh lệch hai sketch cùng lớp là **0.354 / 0.366 / 0.613 điểm phần trăm**. Khi trừ tiếp mức chênh cũng xuất hiện giữa hai lớp khác nhau, mức còn lại là **+0.129 / -0.126 / +0.230 điểm**. Quan hệ theo hậu tố có thể gộp cả từ đa nghĩa hoặc tên khác loài. Do đó việc một hướng ngôn ngữ có mặt trong ảnh cùng lớp chưa đủ để coi nó là biến thiên riêng cần loại bỏ. [Ext-1](sketchy_1.json) · [Ext-2](sketchy_2.json) · [TU-Berlin](tuberlin.json)

# P1074 · Cận khi phân bổ lại xác suất từ của photo

**Loại cách chỉ sửa từng cặp láng giềng tương hỗ trên pilot.** Giữ nguyên sketch N49, dot và tổng xác suất photo F49 trong từng nhóm. Chỉ đánh giá trên 300 / 252 sketch với toàn gallery. Không suy rộng sang toàn tập. Chạy qua `research.ipynb` trên Kaggle.

| Phép đo | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| P376 thực đo | 75,18 | 80,06 |
| Cận có nhãn cho cặp tương hỗ | 79,04 | 86,54 |
| Cận có nhãn cho thành phần liên thông | 98,05 | 99,28 |

Với sketch q, mỗi nhóm từ G của photo có khối lượng m. Đóng góp khả thi nằm giữa m min(q trên G) và m max(q trên G). Cho từng ảnh đúng đạt đầu trên và ảnh sai đạt đầu dưới. Đếm số ảnh sai bắt buộc đứng trước từng ảnh đúng. Ở AP@200 còn xét tối đa trung bình precision theo từng số hit khả thi. Cận tính trên các khoảng FP32 đã ánh xạ KD, thiên về phía có lợi khi hòa. Khi mở rộng nhóm cận rất lỏng. Đây là hậu kiểm dùng nhãn, không phải phương pháp suy luận.

[Khoảng tin cậy theo lớp](bounds.csv) của cận cặp Ext‑1 là [74,28, 83,39]. `python bounds.py` đối chiếu SHA và kiểm tra 66.672 trường hợp nhỏ có cả hòa. `python report.py ph1074a` và `python rank_check.py` đối chiếu như P1073. PairMax trong scores.csv chỉ dùng đầu trên cho mọi photo, khác cận có nhãn.

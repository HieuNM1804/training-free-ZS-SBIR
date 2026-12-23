# Dùng các hướng ghi của MLP làm bộ nhớ chung

**Loại ứng viên trên Ext‑1.** Phép đọc từ bộ nhớ đạt 47,332 mAP so với 69,159 của fixed-prefix. Kể cả khi tất cả điểm hòa của ứng viên được xử lý thuận lợi nhất và mọi điểm hòa của baseline theo chiều bất lợi nhất, chênh lệch vẫn dưới −21,81 điểm. Không thay nhiệt độ hay thêm tín hiệu để cứu ứng viên.

## Đối chiếu ở cùng điều kiện

| Cách biểu diễn | mAP | P@100 | Đúng nguồn trong top 10 (%) |
|---|---:|---:|---:|
| Fixed-prefix chuẩn | 69,159 | 76,854 | 3,759 |
| Đọc Hopfield trực tiếp | 47,454 | 56,833 | 1,369 |
| Đáp ứng tuyến tính tại 0 | 31,764 | 55,619 | 2,158 |
| Chiếu neuron trực tiếp | 39,280 | 56,405 | 1,904 |
| Xoay trực giao cả bộ nhớ | 44,258 | 60,877 | 2,059 |
| **Ứng viên dùng hướng ghi qua phép chiếu value, trừ đáp ứng ở 0** | **47,332** | **56,710** | **1,365** |

Tất cả mô tả ảnh đều có 512 chiều, cosine thị giác thuần túy. Mỗi ảnh được tính một lần. Không có ảnh tham chiếu, từ điển bên ngoài, dữ liệu seen, nhãn hoặc phân bố gallery trong phép đọc. Ba ma trận bộ nhớ lấy từ cùng trọng số và hạt giống 42 có cùng hash giữa hai miền. Không cần quay lại vector gốc do trường hợp chuẩn bằng 0.

- Phép đọc phi tuyến hơn đối chứng tuyến tính +15,568 [9,760, 21,419] mAP. Truyền hướng neuron qua trọng số của head tiếp theo tốt hơn chiếu trực tiếp +8,052 [2,513, 13,360].
- So với Hopfield trực tiếp, trừ đáp ứng tại 0 làm giảm 0,123 [−0,216, −0,022]. So với bộ nhớ giữ nguyên hình học bên trong nhưng xoay tương đối với CLIP, chênh +3,074 [−3,382, +8,681]. Chưa chứng minh lợi thế nhất quán của chính các hướng được chọn làm mốc.
- Chênh lệch so với fixed-prefix là −21,827 [−27,617, −16,322]. So với mốc lịch sử có photo seen là −22,057 [−28,145, −16,224]. Với B1 đã sửa là −21,471 [−27,607, −15,403]. Khoảng 95% ghép cặp, 5.000 lần lấy mẫu theo 25 lớp của tập phát triển, chưa hiệu chỉnh nhiều hướng nghiên cứu.
- Số mục hiệu dụng tính bằng nghịch đảo tổng bình phương xác suất trên mỗi ảnh, trung bình 48,93 cho sketch và 28,37 cho photo trong 3.072 mục có sẵn. Chênh lệch này là mô tả bổ sung. Không dùng để điều chỉnh phương pháp.

## Điểm hòa có gây giảm mAP không?

Ở cosine thô, 747 sketch có ít nhất hai photo đạt cùng điểm với ảnh nguồn, so với 3 ở fixed-prefix. [Evaluator](../../../tf_sbir/metrics.py) chuyển cosine qua $(s+1)/2$ và chặn giá trị trước khi tính hạng. Làm tròn float32 có thể tạo thêm đồng điểm. Lần kiểm tra cận đầu tiên dùng cosine thô nên không bao hết AP theo evaluator và dừng ở assertion. Đã sửa phép kiểm tra cận cho đúng thang điểm. Toàn bộ số liệu mAP chính thức trong bảng trên dùng evaluator gốc ngay từ đầu.

| Phép đọc | Số truy vấn có đồng điểm với nguồn sau đổi thang | Số truy vấn hòa ở vị trí đầu | Cận dưới mAP | mAP chính thức | Cận trên mAP |
|---|---:|---:|---:|---:|---:|
| Fixed-prefix | 18 | 2 | 69,158971 | 69,158983 | 69,158994 |
| Bộ nhớ | 868 | 1.178 | 47,282029 | 47,331587 | 47,344994 |

Trong một nhóm điểm bằng nhau, có r ảnh trước nhóm, b ảnh sai lớp trong nhóm. Ảnh đúng thứ j trong nhóm có hạng từ $r+j$ đến $r+b+j$. Tổng các đóng góp AP ở hai biên cho cận chính xác, không cần sửa danh sách. Đã kiểm tra trên 35 cấu trúc đồng điểm nhỏ bằng liệt kê hoán vị liên quan, rồi đối chiếu từng truy vấn với evaluator. Mọi AP, P@100, cosine nguồn và số đồng hạng nguồn thô khớp với lượt chính. Các khoảng cận không phải kết quả mới hay khoảng tin cậy. Không thay số lượng hoặc thứ tự gallery.

## Nhận định về đóng góp

Phép đọc bộ nhớ đã có trong [CLOOB](https://arxiv.org/pdf/2110.11316). Dùng hướng ghi neuron qua đường truyền tiếp theo được gợi ý bởi [phân tích tác động của neuron](https://arxiv.org/abs/2406.04341). Điều mới cần kiểm tra là một bộ nhớ thị giác dựng riêng từ trọng số cố định có đủ làm trung gian giữa hai miền hay không. Phép thử này cho kết quả âm. Bằng chứng từ [phân rã từng thành phần](origins.md) vẫn có giá trị chẩn đoán, nhưng không chứng minh các hướng ghi đơn lẻ là một từ điển tốt cho truy hồi.

[Giao thức khóa](writer-protocol.md) · [Mã biểu diễn](../../../experiments/ext1_visual_error_audit/mvp/writer.py) · [Chấm](../../../experiments/ext1_visual_error_audit/mvp/writer_eval.py) · [Các đối chứng](writer-contrasts.csv) · [Đồng hạng](ties.csv) · [Dữ liệu](writer.csv) · [Tái lập](reproduce-origins.md)

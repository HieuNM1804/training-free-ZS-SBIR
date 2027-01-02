# FP có thể phân bổ phần xác suất còn lại của từng photo không?

Đặt trước khi chạy. [Tách đầu đọc](DIRECT_GAP_RESULTS.md) cho thấy giữ Q ở sketch và đổi B sang H (FP photo) giúp mAP@all Ext-1 nhưng hại mAP@200 Ext-2. [Phân tích cùng photo](TAIL_SIDE_RESULTS.md) cho thấy từ mạnh ở sketch nhưng yếu ở photo quan trọng với nhóm ảnh đúng FP xếp thấp. [Cận](CENSORED_NAMES_RESULTS.md) quá rộng nếu chỉ biết 16 xác suất đầu. Hai kết quả này chưa chứng minh lợi ích của H nằm ở phần ngoài top 16.

## Giả thuyết và cách bác bỏ

Nếu H phân biệt tốt hơn giữa các từ bị B xếp thấp, giữ nguyên 16 ID, xác suất và thứ hạng đầu của B rồi phân bổ lại phần còn lại theo H phải cải thiện precision ở ảnh đúng khó và mAP@all so P376 trên cả hai tập, đồng thời bảo vệ đầu bảng tốt hơn dùng H toàn bộ. Nếu chênh không nằm ở chính các từ này, hoặc cơ chế không hơn cách gộp trực tiếp, dừng. Không chọn lại số từ sau khi biết kết quả.

Mọi photo chỉ dùng hai đầu đọc trong cùng một lượt ViT-B/32. Giữ sketch Q, phân bố q, b, h lần lượt từ Q, B, H với cùng 32.875 từ, cùng hệ số 90. A là 16 từ đầu theo b, phá hòa theo chỉ số. Trên A giữ b, còn lại đặt rᵢ=min(c,λhᵢ), c=min b trên A. Chọn λ cho tổng r bằng 1. Đây là nghiệm duy nhất cực tiểu KL(r||h) dưới các ràng buộc trên vì h dương và nghiệm trên phần chưa chạm trần phải tỷ lệ h. Tính bằng sắp thứ tự giảm dần và tìm số phần tử chạm trần. Chấm q·r. Không dùng ảnh khác, cả lúc dựng chỉ mục.

## Đối chứng và báo cáo

- FP cosine, P376 q·b, thay toàn bộ bằng q·h, trung bình phân bố, trung bình logit, phân bổ đều phần còn lại. So thêm với trung bình hai bản cùng sketch đã có trên P376.
- Bỏ trần, đảo B và H, giữ thứ tự B bên ngoài A nhưng gán phổ xác suất của phép thử, và ngược lại giữ phổ B với thứ tự H. Hai đối chứng cuối tách định danh khỏi độ tập trung. Báo số từ chạm trần.
- Đo precision tại hạng đúng của cùng 100 ảnh đúng FP cao nhất và phần còn lại cho từng sketch. Chỉ dùng nhãn sau khi chấm. Báo mAP@all và @200, P@100/200, tỷ lệ trắng top 200, hạng đúng đầu và hai nhóm lỗi đối nghịch. Khoảng 95% ghép theo lớp, 10.000 lượt, seed 42. Kiểm tra tính độc lập khi đổi cả batch sketch lẫn photo, chuẩn hóa, trần, độ khớp với evaluator KD-SBIR ở cấu hình chính. Giữ ảnh trùng. Không dùng TU-Berlin.

Phép tách đầu và phần còn lại đã có trong [distillation](https://arxiv.org/abs/2602.20816), ràng buộc xác suất sau top k có trong [nghiên cứu phân bố bị cắt](https://arxiv.org/abs/2605.10407). [P496](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P496/README.md) đã tách thứ tự và xác suất khi bỏ MLP. Chỉ kiểm tra giả thuyết về vai trò khác nhau của hai đầu đọc trên cùng photo, không nhận phép chiếu hay tách phân bố là đóng góp mới.

# P116b · Hướng của logit trong value mang thông tin nhận lớp

**Loại phép cắt.** Trên Ext‑1, mAP giảm ở cả 25 lớp. Mỗi head có 49 vị trí. Với h là logit trừ trung bình và chuẩn hóa, thay V bằng (I−hhᵀ)V rồi đọc bằng attention gốc. Viết lại thành a−hhᵀa cho thấy phép này loại phần biến thiên bậc nhất của trọng số quanh phân bố đều. Nếu chỉ có hai mức logit thì kết quả đúng bằng trung bình. Kiểm tra giới hạn (tệp cục bộ).

Chỉ giữ trung bình và thành phần bị cắt cho 66,222, giữ phần bù cho 50,622, FP đầy đủ 69,159. Giữ độ dài phần lệch khỏi đều nhưng theo hướng ban đầu cho 65,959. Hướng mang tín hiệu hữu ích. Không thể quy giảm điểm chỉ cho việc attention trở nên đều hơn. Đổi cả hai phía làm mất 18,537 điểm, trong đó riêng sketch mất 10,475 và riêng photo mất 5,078. Với query CLS tự nhiên, độ giảm còn lớn hơn 4,852 điểm [3,166 · 6,493]. Chưa có lý do để gọi chiều này là nhiễu miền.

P116 dừng trước chấm do danh sách tên cấu hình cũ ở worker. P116b sửa danh sách và checksum. Hai T4 hoàn tất phần chấm trong 1459 và 1446 giây. Đã kiểm tra 142 phần, năm mốc tái lập P115 trên 14.179 sketch. Dùng nhánh `research/visual-selection-write`, chạy `finish.offline()` từ thư mục dự án với module trong `experiments/visual_selection_write`, rồi `worksheet.py P116b`. Gói Kaggle lưu cùng kết quả. Không đổi hệ số để cứu phương pháp.

[Phép thử](plan.md) · Bảng đầy đủ và độ bất định (tệp cục bộ) · [Theo lớp](classes.csv) · [Tách bộ ba](strict.json).

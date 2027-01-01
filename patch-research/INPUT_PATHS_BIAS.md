# Ảnh hưởng của việc chọn mẫu theo AP

Hậu kiểm chốt sau khi thấy kết quả hai hướng trên nửa gallery Ext-1. Ô trắng thắng ở nguồn có F − P cao khi đánh giá ở đích. Tuy nhiên việc chọn theo chính F có thể ưu tiên mạnh các trường hợp mà can thiệp làm giảm F. Hai nửa vẫn có chung lớp và cùng sketch. Hiệu số trên AP cũng có thể đến từ tính phi tuyến của xếp hạng.

Dùng lại đúng B, C, P, F đã khóa trên cả hai split. Tính kỳ vọng trên toàn bộ vị trí trắng với trọng số bằng nhau trong từng sketch, làm tương tự cho ô có nét. Đo riêng tại vị trí bộ chọn giao mới đã lưu, vị trí gần FP và vị trí do bộ chọn gallery cũ đã lưu. Với các vị trí được chọn, báo riêng phần trắng và có nét nếu có. Không dùng nhãn để tạo bất kỳ vị trí hoặc nhóm nào trong phép kiểm tra này. Không huấn luyện, tối ưu điểm hay đề xuất bộ chọn khác.

Đánh giá trên toàn gallery. Báo AP và P@100/200 như giao thức chính, kèm hiệu số trung bình cosine của các photo cùng lớp trừ khác lớp, nhân 100 để dễ đọc. Đại lượng cuối tuyến tính theo vector đã chuẩn hóa tại mỗi trạng thái, không có phép cắt top K hay sắp hạng. Nó chỉ dùng cho chẩn đoán sau khi khóa vị trí. Tính F − P, F − C, C − B, P − B và hiệu tương tác F − P − C + B trên cả ba thang. Bootstrap ghép lớp như trước. Nếu dấu không giữ trên thang cosine thì không diễn giải hiệu AP là bằng chứng của tương tác cùng dấu trong điểm tương đồng.

Các nhóm ô được chọn theo phương pháp có thể khác nhau về số lượng, lớp và độ khó. Không so trực tiếp nhóm con giữa các bộ chọn. So sánh ô trắng và ô có nét tính trên cùng sketch có cả hai loại. Không mở thêm hướng tìm điểm từ hậu kiểm.

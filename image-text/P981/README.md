# P981 · Tỷ trọng lỗi và số điểm mất tuyệt đối

Chuyển từ cosine N49/F49 sang P376, số điểm AP mất do lớp cạnh tranh của P977 thay đổi −0,641 [−1,678, 0,477] / −3,643 [−7,532, 0,323]. Ở các lớp sai khác, thay đổi −21,010 / −14,081. Lượt không hit đóng góp 0 / +0,298. Chưa thể kết luận text làm tăng thiệt hại do đối thủ dù tỷ trọng của nó tăng. Khi chỉ giữ các lượt có hit ở cả hai đầu đọc, thay đổi cho đối thủ −0,641 / −3,462, hai CI vẫn chứa 0. Tên đối thủ lấy từ đầu đọc có text, có thể ưu tiên chính các lỗi giữ lại ở P376. Đổi nguồn chọn lớp sai là phép thử tiếp theo.

Trung bình hai chiều trên hai nửa gallery. Chỉ chẩn đoán hậu kiểm có nhãn trên mẫu 1.000 / 840, không dùng thay benchmark. Bootstrap ghép cụm lớp seed 42, 10.000 lượt. Chạy report981.py sau P980b, P977 và P946. [Thiết kế](plan.md) · [Bảng](effects981.csv).

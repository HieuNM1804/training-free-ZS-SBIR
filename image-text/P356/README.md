# P356 · Từ yếu ở sketch nhưng đứng cao trong photo

Chẩn đoán có nhãn, hai nửa gallery P353. Giữ nguyên tên đúng và dãy xác suất, chỉ thay thứ tự từ thay thế. Đối chiếu cả hai đầu mút của mọi sketch với P354 cho sai lệch bằng 0. Phân rã ba nhóm Shapley trực tiếp trên chênh dot giúp tránh chuẩn hóa theo nhóm. Nhóm A có mặt ở 32 từ thay thế đầu của ít nhất một trạng thái sketch, B ngoài cả hai nhưng thuộc top 32 photo, C ngoài cả hai và ngoài top 32 photo.

Trên 920/720 sketch có tên, A +3,511 / +6,006 AP, B +3,192 / +3,930 AP, C +0,634 / +0,214 AP. B trừ C +2,559 [1,682, 3,683] / +3,715 [2,601, 4,855]. Dùng dot trực tiếp +2,559 / +3,713. P@100 cũng tăng cùng chiều. Với tên đúng vốn ngoài 512, B +10,412 / +14,174. Kết luận chỉ áp dụng trên các lựa chọn dùng nhãn ở P353. Ngưỡng 32 và độ tập trung của photo có thể tự giải thích chênh lệch do trọng số B cao hơn. Chưa kết luận từ B có ý nghĩa đặc biệt. Không đưa thông tin photo vào sketch khi truy hồi.

Chạy launch.py, fetch.py rồi report.py sau P355 theo cấu hình P353. contrast.csv chứa cả Shapley tách dấu 5 nhóm, khác phân rã 3 nhóm. shares.csv tính tỷ lệ thay đổi tuyệt đối từng nhóm trên tổng độ lớn năm phần, ca tổng bằng 0 đóng góp 0.

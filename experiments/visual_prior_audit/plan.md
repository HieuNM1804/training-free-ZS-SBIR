# P148 · Bỏ CLS hay tăng tín hiệu patch?

Khóa kế hoạch 2026-12-25T13:07:47.012468+07:00. Chỉ Ext‑1 đã khảo sát. P108 thấy AR tăng 17,924 điểm ở 25/25 lớp, trong đó 8,939 từ ảnh đúng ban đầu sau hạng 1000. AR giữ tỷ lệ giữa mọi patch trong một head. P109 chỉ tách phần cộng residual sau attention. Chưa thể quy mức tăng cho vật thể lệch tâm.

Tại mỗi head dùng xác suất tự chú ý a gốc. S là value CLS, M là trung bình có trọng số của value patch có điều kiện trên 49 patch, cả hai gồm bias. Xét (1−a)M+aS gốc, (1−a)M bỏ self, M+aS tăng patch, M là AR. Giữ Wo, bias, residual, MLP, phép chiếu, cosine. Hai ô giữa cố ý không chuẩn hóa lại để tách hai tác động. Tái lập AR từ 50 xác suất và đối chiếu softmax 49 của P108. Tách phía sketch và photo.

H1 dự đoán lợi ích tăng thông điệp patch lớn hơn bỏ self. Chênh lệch Shapley bằng mAP tăng patch trừ mAP bỏ self. Đòi cận dưới CI95 dương cho chênh lệch đó, xác suất sửa lỗi KD và biên thô trên cùng lỗi CLIP. Báo tương tác, đối chứng A thay a bằng trung bình trong 12 head, B tráo a giữa head. Không quy cho vị trí. H2 đối chứng ClearCLIP dùng cos giữa trung bình 49 vector đơn vị. Đòi QQ thắng QK và đường chéo với CI95 dương trên mAP và sửa lỗi CLIP. So cả với FP và Psham. Tính mới thuật toán thấp dù thắng. Không cứu kết quả bằng trộn hay tuning.

Chấm mAP@all, @200, nguồn, cặp sửa/hỏng, vào/ra 200, bootstrap ghép 25 lớp 10000 lần seed 42. Ước lượng trọng số mất AP gốc 1/(Rr) với tối đa 16 đối thủ phân tầng mỗi dương, tách hòa. Giữ CLIP cố định, đúng một sketch, mọi photo độc lập gồm trùng, KD gốc, Kaggle offline. Không chuyển tập. Không dùng kết quả chọn một hàng làm phương pháp.

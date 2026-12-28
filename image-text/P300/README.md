## P300 · sketch-path-intercept

Loại đường truyền tuyến tính từ chênh lệch patch qua cổng cố định. Mẫu 40 sketch mỗi lớp chỉ đạt 24,63 / 25,18. Tín hiệu còn đi qua các cổng nên chưa thể kết luận nguyên nhân.

# P300 · Đường truyền của tín hiệu thay đổi theo vị trí

P298 và P299 gợi ý so sánh cặp còn mạnh nhưng cạnh tranh nhiều đối thủ kém. H1 cho rằng phần trực tiếp từ tín hiệu chung và các hằng số qua các cổng của ViT có thể che dấu phần thông tin khác nhau giữa các patch. Giữ nguyên toàn bộ attention, độ lệch chuẩn LayerNorm và cổng sigmoid của QuickGELU trên chính sketch. Tại các giá trị đã quan sát này, mạng là một ánh xạ affine. Truyền riêng C_i − mean(C) ở đầu ra conv1 qua phần tuyến tính, CLS khởi đầu bằng 0. Chuẩn hóa hướng cuối và đưa vào đúng 32.875 từ P249. Không tái mã hóa, không chỉnh ảnh. Thử C_i nguyên, hằng số còn lại, chỉ tách khác biệt giữa patch ở đầu block cuối và tăng gấp đôi phần bị bỏ. Khôi phục tín hiệu trước chuẩn hóa bằng tổng hai thành phần. Chỉ chấp nhận nếu hơn DD ≥1,5 ở cả hai với CI cụm dương, tăng ròng hit@32 và hơn đối chứng. Mẫu 40 mỗi lớp, ảnh đúng ghép với toàn bộ gallery. Đối chiếu DecompX, ALTI, Gandelsman, TraceCLIP. Phân rã không tự nó là novelty. Thử nghiệm đo tính đủ của đường value trực tiếp. Cổng vẫn chứa thông tin nội dung nên thất bại không chứng minh sketch không có tín hiệu.


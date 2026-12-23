# Tên đứng đầu ở photo có làm sai thứ hạng truy hồi?

22/12/2026 · `research/photo-leader-mass` · `4922e206` · Sketchy Ext‑1 phát triển. GPU 0 B1, W₀ riêng rẽ với 601 tên. GPU 1 Z với 32.875 từ. Giữ nguyên ViT‑B/32, xử lý từng ảnh, không học, không thay ảnh hay điểm tổng hợp. Mọi photo kể cả trùng đều tham gia. Chỉ dùng nhãn trong chẩn đoán sau khi tính điểm.

Xuất phát từ [thí nghiệm độ tập trung](role_b1shape.md). Kế thừa nguyên tắc đo hiệu AP khi sửa có chọn lọc từ [Bolya và cộng sự, TIDE, ECCV 2020](https://arxiv.org/abs/2008.08115) và đọc thành phần CLS bằng text từ [Gandelsman và cộng sự, ICLR 2024](https://arxiv.org/abs/2310.05916). Ở đây dùng can thiệp trước và sau MLP cuối với LayerNorm tính lại, không coi chênh lệch là phân rã tuyến tính. Đây là kiểm tra giả thuyết, chưa đề xuất một phương pháp chính.

Với vector đáp ứng r trên D tên của photo, w và v là hai tên dẫn đầu, d = r_w − r_v. B1 dùng r = Ag có dấu, W₀ và Z dùng xác suất. Giảm riêng ưu thế w bằng r′ = r − λd(e_w − 1/D), 0 ≤ λ ≤ 1. Đây là hướng duy nhất bảo toàn tổng và mọi chênh lệch giữa các tên còn lại. λ = 1 làm hòa hai tên. Hiệu điểm là λd(1/D − p_w) chia chuẩn truy vấn đối với B1. Không cần thay đổi thứ tự nghiêm ngặt thành thứ tự đảo.

Dự báo nếu MLP cuối tạo ưu thế sai thì làm hòa ở photo có hai tên đảo thứ tự qua MLP sẽ cải thiện AP so với gốc và với đối chứng hoán đổi chỉ báo trong cặp kề nhau cùng tên đầu theo d. Cặp lẻ giữ nguyên. Kiểm tra cận trên bằng cách cho phép chọn λ riêng từng cặp theo nhãn và ưu tiên ảnh đúng khi hòa. Tách riêng trường hợp chỉ hạ điểm photo sai, chỉ hạ photo đúng, làm hòa mọi photo và cận riêng cho tập bị đảo. Cận này áp dụng cho AP toàn bộ. Mọi can thiệp có nhãn đều bị cấm khi suy luận.

Bootstrap ghép theo 25 lớp 5.000 lần, seed 42. Loại hướng đảo qua MLP nếu kém ngưỡng hoặc CI chạm 0 so với gốc hoặc đối chứng. Ngưỡng cho Z và W₀ là +1,5 mAP, B1 cần +4 và vượt W₀. Cận thấp thì dừng cả họ tương ứng. Cận cao một mình không phải kết quả. Không thử thay hệ số.

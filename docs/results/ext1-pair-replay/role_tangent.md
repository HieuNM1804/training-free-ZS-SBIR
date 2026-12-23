# Loại đầu đọc tiếp tuyến chỉ dùng sketch

18/12/2026 · [Kế hoạch](role_tangent-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_tangent.py) · [Bảng](role_tangent.txt) · [Kết quả](role_tangent.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_tangent_report.py)

Dùng 49 đáp ứng patch R, đặt M = RᵀR. Mỗi truy vấn cho đúng một vector đơn vị ở cột đầu. Photo giữ nguyên CLS. Dùng chuẩn RGB của CLIP, không thêm tiền xử lý, không đổi điểm sau so cosine, không ước lượng từ dữ liệu khác. Mỗi ảnh được đọc từ bộ nhớ đệm đã xác minh của đúng một forward. Mọi nhãn chỉ đi vào bước đánh giá. Việc tính vector cần hai tích với R tốn O(49 × 512), không tạo ma trận M.

| Sketch | mAP@all | P@100 |
|---|---:|---:|
| CLS q |30,16|41,41|
| Mq đã chuẩn hóa |63,99|71,86|
| (I−qqᵀ)Mq đã chuẩn hóa |60,41|69,28|

Loại ngay ở ngưỡng 71,39. Bỏ phương song song q làm giảm 3,58 điểm [−4,86, −2,39] và chỉ 2/25 lớp tăng so Mq. Kém fixed-prefix zero-data 8,75 điểm [−13,21, −4,55]. Kết quả ủng hộ phân biệt hai mệnh đề. Một hướng có thể tách các photo gần ngang điểm khi biết thứ tự của CLS hoặc z. Dùng riêng hướng đó không bảo toàn thứ tự trên toàn gallery. Dữ liệu hiện tại chưa chứng minh nguyên nhân nào chi phối phần còn lại. Không dùng phép nội suy điểm để cứu hướng này.

[Kiểm tra đầu vào](role_rgb_exact.md) tái lập đúng từng phần tử CLS và fixed-prefix từ RGB của 31.279 ảnh theo chuẩn hóa trên GPU. [Đo tác động lên AP](role_crosscost.md) cho thấy 60,21% thiệt hại khi thay z bằng hướng tiếp tuyến đến từ ảnh sai vượt hơn nửa số ảnh đúng, so với 3,96% khi chỉ loại hướng CLS khỏi Mq.

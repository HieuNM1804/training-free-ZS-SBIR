# Quan hệ cùng lớp không đồng nhất với tên từ, nhưng chưa giải thích được lỗi

Đây là chẩn đoán có nhãn, không phải method deployable. Giữ nguyên graph semantic và cấu hình output-only LAME của lượt trước; nhãn chỉ được dùng để phân tích cạnh và dựng đối chứng oracle. Cả hai split dùng toàn cohort không nhãn của LAME, chấm cùng 768 query pilot.

Trong các cạnh sketch→photo đúng lớp, 26,43% / 30,41% cặp có từ đứng đầu khác nhau. Cạnh photo→photo đúng lớp có tỷ lệ thấp hơn: 14,69% / 12,31%. Tuy nhiên mức bất nhất tên từ trên cạnh đúng tương quan với thay đổi AP của joint LAME chỉ +0,068 / −0,065. Hai dấu ngược nhau và độ lớn nhỏ chưa ủng hộ giả thuyết đây là nguyên nhân chính của suy giảm retrieval.

| Đối chứng chẩn đoán | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Loại mọi cạnh sai lớp bằng nhãn | +1,668 | +1,992 |
| Bỏ ngẫu nhiên cùng số cạnh ở từng hàng | +1,209 | +0,856 |

Đối chứng ngẫu nhiên dùng **số cạnh giữ lại tính bằng nhãn**, nên cũng không hợp lệ như phương pháp không nhãn. Nó chỉ tách một phần tác dụng của giảm cường độ graph khỏi chọn đúng cạnh. Oracle này không phải cận trên của mọi thuật toán/graph; không suy từ mức tăng dưới4 rằng toàn hướng transductive bất khả thi. Một số nghiệm chạm giới hạn100 vòng.

Kết luận: có lexical disagreement xuyên miền, nhưng chưa có bằng chứng đủ mạnh để lấy nó làm giải thích nhân quả hoặc contribution. Không phát triển một phương pháp chỉ đổi tên label propagation thành equivalence inference dựa trên bảng này.

Chạy Kaggle offline hai T4, không gradient/training, thời gian khoảng10giây mỗi split. Source hash khớp manifest; giữ per-query AP/P và class profiles để kiểm tra. [Mã](../research/lexical_agreement/audit.py) · [Bằng chứng](results/lexical-agreement/evidence.zip). Archive SHA-256 `81ab6fa1aad23d677223940cf562636cc523ddb0251774648c8834dffcb6d78d`.

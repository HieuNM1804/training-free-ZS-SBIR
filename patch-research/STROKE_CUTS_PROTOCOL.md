# Đường biên patch cắt qua nét có gây lỗi không?

[Nhánh dịch tròn](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/7f86127b/docs/results/patch-phase-audit/results.md) phát hiện đổi tên ở nhiều sketch khi dịch 16 pixel nhưng có thể cắt vật thể ở rìa. [Can thiệp hai cấp](DIRECT_ARRANGEMENT_RESULTS.md) chỉ ra cần cả chi tiết và vị trí. Thử cơ chế cụ thể hơn. Nếu các đoạn nét nằm trọn trong patch giúp CLIP nhận dạng, một ảnh có ít chỗ nối nét bị đường biên cắt hơn sẽ cho AP cao hơn.

## Thiết kế

Giữ tất cả pixel 224 × 224. Thêm đúng 32 pixel trắng theo mỗi trục thành ảnh 256 × 256. Bốn lưới thử có lề trên và trái 8 hoặc 24 pixel. Mỗi lưới dịch tâm hình cùng khoảng cách. Dùng mã vị trí 8 × 8 nội suy bicubic từ 7 × 7, CLS không đổi. Giữ photo B gốc và Q như P376. Ngoài ra, chấm lưới căn giữa 16,16 và P376 gốc. Mỗi cách đọc đều đảm bảo ảnh không vượt biên và không mất nét.

Một chỗ cắt là hai pixel kề ngang hoặc dọc cùng có độ xám dưới 128 và khác ô trên trục tương ứng. Với mỗi sketch, so hai lưới ít và nhiều chỗ cắt nhất, hòa lấy chỉ số nhỏ nhất. Hai đối chứng là trung bình AP khi chọn đều một trong bốn lưới và trung bình xác suất của bốn lần đọc. Tính thêm trần chọn theo AP, hậu kiểm bằng nhãn sau khi chấm. Đo tỷ lệ đổi từ, độ tương hợp của số chỗ cắt với dấu chênh AP trong sáu cặp và mức cứu các trường hợp FP mạnh, P376 trắng. Đo ảnh hưởng độ lệch tâm bằng so sánh bốn điều kiện dịch cố định. Rủi ro là đổi số ô và nội suy vị trí có ảnh hưởng riêng. Chỉ so các lưới cùng hình học để kiểm tra cơ chế cắt nét. Không coi khảo sát nhiều lưới hay phép trung bình là đóng góp.

[Making Vision Transformers Truly Shift-Equivariant](https://arxiv.org/abs/2305.16316) đã xem xét lấy mẫu thích ứng. [Phase Marginalization](https://arxiv.org/abs/2606.08132) đã nghiên cứu nhiều pha trong dự đoán dày. Nhánh này xét đồng thời tính toàn vẹn nét và sự thay đổi quyết định truy hồi của một sketch, không cần thêm mô hình. Chỉ phát triển chọn theo số cắt nếu thắng rõ cả lưới nhiều cắt và chọn đều trên hai split. Chấm mọi truy vấn theo [giao thức trực tiếp](DIRECT_GAP_PROTOCOL.md). Chưa dùng TU-Berlin.

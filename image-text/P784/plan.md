# P784 · Thiệt hại còn lại khi đã có ảnh đúng trong top 200

Khóa theo P783. Hậu kiểm P376 toàn tập, kiểm SHA và mAP gốc. Tách nguồn mất AP theo độ phủ đúng ở 200 đầu và AP. Phân biệt truy vấn có ảnh đúng nhưng AP dưới 50 với AP cao, chia thêm nhóm có dưới nửa top 200 đúng. Tính cả tỷ lệ ảnh đúng và tỷ lệ tên đúng top 32 khi có nhãn trong từ điển. Trên mỗi nhóm tính khối mất tính trên mọi truy vấn và trần nếu chọn trong bốn cách đọc cũ. Mục tiêu nhận diện thành phần có thể sửa, không tối ưu cấu hình. Nhãn chỉ hậu kiểm. Bootstrap lớp 10.000 seed 42. Nếu phần lớn thiệt hại ở nhóm đã hit nhưng AP thấp và chưa đủ nhờ đổi cách đọc thì đo tác động của phân bố từ trên cùng truy vấn ở mẫu P767.
2026-12-29T04:26:12.7658466+07:00

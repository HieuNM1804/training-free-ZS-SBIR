# P341 · Một sketch, không có đối tác đối chiếu

Hậu kiểm P302. Loại tên lớp, giữ toàn bộ cặp trong 32 từ DD. Với từng sketch, chỉ dùng nửa A xác định ưu tiên và trọng số bằng độ chênh AP tuyệt đối của cặp từ. Nửa B chấm hướng ưu tiên DD. Đổi vai, trung bình trên sketch rồi bootstrap 10.000 theo lớp, seed 42. H1 yêu cầu tỷ lệ có trọng số cao hơn không trọng số và trên 50%, CI đều dương ở nhóm ngoài hạng 512 của cả hai split. So với tỷ lệ hai nửa đồng thuận và chênh AP trung bình của phép chọn một trong hai từ theo DD so với tung đồng xu. Phép đo hậu kiểm không thay điểm retrieval.

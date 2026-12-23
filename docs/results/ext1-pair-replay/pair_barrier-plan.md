# Phần lỗi nào do thứ tự patch và phần nào nằm ngay trong nội dung?

Ext‑1 phát triển, T4, nhánh `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Tiếp [đối chứng ghép điểm](matched_read-plan.md) và [cận hình học](common_ray.md). Phép đo có nhãn, cùng đặc trưng, cùng gallery, không đổi thuật toán. Với mỗi cặp ảnh đúng i bị j khác lớp vượt ở F, giữ chi phí đúng theo AP của F là 1/(P r_i). Tách ba phần bằng dấu tích vô hướng với p_i−p_j.

1. Có tiền tố thắng. Ít nhất một trong 49 tổng tiền tố của m/b theo thứ tự attention có biên dương.
2. Không tiền tố nào thắng nhưng ít nhất một patch thắng. Tín hiệu sửa cặp còn trong nội dung địa phương, ràng buộc về thứ tự cản nó. Tách thêm khi có ít nhất một ô có nét thắng.
3. Không có patch nào thắng. Không một phép gộp không âm chung nào trên 49 vector này có thể sửa cặp. Giới hạn chỉ áp dụng khi giữ nguyên hướng mỗi ô và đầu đọc photo.

Báo chính xác theo dấu ở float64 và tách mọi trường hợp trong vùng ±1e−5 quanh ngưỡng. So phần 2 và phần 3 trong phần bắt buộc sai, giữ giả thuyết thứ tự cản nhiều hơn nếu CI 95% chênh dưới dương. Bootstrap 25 lớp 5.000 mẫu seed 42. Đóng góp AP đo ở hạng cũ không phải điểm lấy lại được. Kiểm tra tổng chi phí với AP F từng sketch, đối chiếu một số cặp bằng PyTorch trực tiếp. Truy riêng ảnh nguồn i và sai đứng đầu jF. Bổ sung chỉ báo mọi ảnh sai còn vượt i ở M bằng cách tính lại đối thủ mạnh nhất M cho các ca chưa phân giải khi jF khác jM và M đưa i vượt jF. Báo mọi sai khác về tái lập nếu có.

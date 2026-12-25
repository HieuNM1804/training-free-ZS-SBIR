# P163 · Ưu tiên photo của CLIP gốc còn thấy rõ ngay cả ở sketch khác lớp

Đo cùng 2.500 nguồn và 123.750 cặp trong lớp như P162. Đối chiếu biên trung bình C với lần đo CPU, chênh tối đa 7,68 × 10⁻⁸. Tỷ lệ C dương lệch tối đa một cặp trên 4.950 mỗi lớp. D là nửa hiệu hai biên đúng. Đo E từ 98 sketch khác cùng lớp và F từ 2.400 sketch ngoài lớp. Phần giải thích dùng 1−Σ(D−F)²/ΣD², không khớp hệ số. Không dùng E hoặc F khi truy hồi.

|Cấu hình, tập cặp|F đúng dấu|Phần giải thích bởi F|Phần giải thích bởi E|
|---|---:|---:|---:|
|CLIP, tổng đúng nhưng chỉ một chiều đúng|93,12%|85,31%|94,61%|
|Psham, tổng đúng nhưng chỉ một chiều đúng|60,26%|2,59%|81,37%|
|CLIP, toàn bộ|87,54%|82,41%|93,25%|
|Psham, toàn bộ|55,64%|−4,71%|72,10%|

Bác giả thuyết ưu tiên chung ở Psham. Cận 95% của phần giải thích bởi F trên cặp xung đột là [−4,09%, 9,58%]. Dự đoán đúng dấu hơn ngẫu nhiên vẫn chưa mô tả được độ lớn. CLIP gốc là đối chứng, phần giải thích [82,71%, 87,61%] trên cặp xung đột riêng. Hai tập xung đột khác nhau. Hàng toàn bộ dùng cùng cặp. Chưa biết đóng góp vào AP toàn bảng hoặc cơ chế gây ra hiện tượng. Phép đo giữ tham chiếu ngoài lớp cố định, bootstrap 25 lớp photo 10.000 lần seed 42. [Kế hoạch](plan.md) · [Kết quả](decision.json).

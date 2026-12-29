# P887–889 · Photo dễ xuất hiện ở nhiều lớp sai cũng đạt AP đúng cao

Chỉ hậu kiểm D trên 83 lớp tách biệt. Nửa kia dùng làm bộ đo, luôn bỏ lớp của photo khỏi bộ đo. Phân hạng trong mỗi nhóm 16 photo cùng lớp bằng mất AP mà một ảnh gây ra ở lớp sai. Mỗi nhóm chia đôi, chia tỷ lệ nếu hòa. Ghép cụm lớp 10.000 seed 42, cố định bộ đo. Giữ mọi photo. [Thiết kế](plan.md) · [Độ nhạy](plan889.md) · [Bảng](effects.csv).

|Phân nhóm N50|Nửa chẵn|Nửa lẻ|
|---|---:|---:|
|Đóng góp nhóm cao vào ΔAP khi thay N50 bằng N49|+3,271|+3,501|
|Đóng góp nhóm thấp|−1,440|−1,171|
|Chênh đóng góp|+4,710 [3,875, 5,627]|+4,672 [3,897, 5,447]|
|Đóng góp đúng lớp nhóm cao trừ thấp ở N50|+5,583|+4,049|

Khi chia theo trung bình mất AP của N50 và N49, chênh đóng góp vẫn +3,901 / +3,594. Khi chia theo F49 còn +2,458 / +1,398. Không thể quy trực tiếp biến thiên cho ảnh sai vì trọng số phụ thuộc đồng thời vào hạng ảnh đúng. Không dùng các mức thu hút này khi suy luận.

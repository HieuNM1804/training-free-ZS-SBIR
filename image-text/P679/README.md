# P679 · Cùng trừ một photo có thể tạo tín hiệu giả

Tham chiếu riêng D, 83 lớp, 16 ảnh mỗi lớp và hai sketch mỗi ảnh. Trừ tâm miền bằng nửa lớp đối diện. Với s₁,s₂ là hai bản vẽ cùng nguồn, p là photo, đo tương đồng giữa s₁−p và s₂−p. Dùng tất cả cách đổi sang nguồn khác trong lớp. Bootstrap lớp 10.000 lần seed 42 với thống kê tham chiếu cố định.

Cosine trung bình đạt 0,674. Thay s₂ bằng bản vẽ của ảnh khác trong lớp cho 0,613. Giữ cả hai sketch và thay p bằng **cùng một photo sai nguồn** cho 0,691. Chênh đúng trừ sai nguồn −0,01721 [−0,01975, −0,01475], chỉ 2/83 lớp dương. Hai bản vẽ có thể đồng ý hơn khi sai ảnh nguồn.

Gọi S là chênh tích vô hướng giữa hai sketch cùng nguồn và khác nguồn. Gọi J là chênh tích vô hướng sketch và photo cùng nguồn so với khác nguồn, lấy trung bình hai slot. Giữ p và đổi một sketch cho chênh S−J = 0,047738−0,018597. Đổi photo trong cả hai hiệu cho chênh −2J. Chuẩn của photo triệt tiêu sau cân bằng. Kiểm tra đẳng thức với I, moment chéo M và biến thiên W, sai số tối đa 2,23e−16. M và W ước lượng trên nửa lớp còn lại, chuẩn Frobenius bằng một. W cho J = 0,001376 so với 0,000619 của M. Chưa đủ lý do để triệt W hoặc tối đa hóa M. [Bảng](results679.csv) · [Kế hoạch](plan.md). Cache abd630, chạy report679.py để tái lập phân tích. Dùng quan hệ nguồn tham chiếu, chưa chấm trên tập phát triển.

## P680 · Tách phần có hướng

K = E[spᵀ−psᵀ] trên nửa tham chiếu còn lại, với s là trung bình hai sketch và p là ảnh nguồn sau trừ tâm từng miền. Tính sᵀKp trên nửa giữ lại. Đối chứng thay p khi xây K bằng trung bình 15 ảnh còn lại cùng lớp. Không dùng nhãn để suy luận. Kiểm tra thêm (KC+CK)/2 với C là moment từ điển trừ tâm, chuẩn hóa trace bằng 512. Đây là kiểm tra tuyến tính trong không gian logit đã trừ tâm, chưa chấm phân bố DD sau softmax.

Đổi từ đối chứng sang đúng nguồn cải thiện biên ảnh nguồn so với ảnh khác cùng lớp ở 77/83 lớp thị giác và 79/83 qua C. Với ảnh khác cùng lớp so với lớp khác, chỉ còn 51/83 và 50/83. Chênh trung bình có CI dương nhưng không đủ độ nhất quán theo [ngưỡng](p680.md). Loại, không dùng K cho MVP. [Bảng](results680.csv). Tái lập qua report680.py. Đây là số lớp có chênh dương của biên trung bình, không phải top 1.

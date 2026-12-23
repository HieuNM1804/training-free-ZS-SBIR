# Tách tử và chuẩn trong đáp ứng của photo

17/12/2026, `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. T4, Ext‑1 phát triển, 17.100 photo. Cùng [h](mass_self.md) và [thành phần trực giao](mass_schur.md). Đặt T là căn có dấu theo tọa độ, p là hướng photo sau căn và chuẩn, N(M)=pᵀT(M)p, D(M)=||T(M)||F. Tách h=N(C)/D(C)−N(B)/D(B) bằng trung bình hai thứ tự thay tử và nghịch đảo mẫu, kiểm tra cả khi T là đồng nhất và p=f. Lúc đó N(C)=N(B) do (C−B)f=0.

Với mọi cặp, xét riêng khi hai phần xếp hai ảnh trái chiều. Hỏi phần chuẩn có dự báo cùng hướng thay đổi ở cả hai nhóm phiếu và cả hai thứ tự không. Chỉ giữ giải thích theo chuẩn nếu bốn cận dưới đều dương. Nếu nhóm trái chiều nhỏ hơn 10% số cặp thì không kết luận phần nào trội. Báo độ phủ. Không sửa điểm. Bootstrap ghép theo lớp, 5.000 lần seed 42. Phân tích chỉ áp dụng cho h, chuẩn nhìn từ sketch cố định tự triệt tiêu trong retrieval.

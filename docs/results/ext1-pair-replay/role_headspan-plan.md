# Tách đồng biến theo tổng attention và phần riêng giữa các head

18/12/2026 · research/patch-head-dependence · e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle T4 · Chỉ Sketchy Ext‑1 phát triển. Chẩn đoán nối tiếp [phép tách vị trí](role_orientation.md). Giữ nguyên RGB, đủ ảnh trùng, 49 patch, CLIP khóa trọng số, không tạo thêm view hay dùng thống kê gallery. Không thay evaluator. Nhãn sau trích xuất.

Với U,D như role_orientation, đặt H=I−11ᵀ/49 và Tᵢₕ=aₕᵢ/√‖mᵢ‖. U=TW với W là 12 hàng value trung bình từng head sau chiếu ra 512 chiều. Do vậy L=sym(WᵀTᵀHD) và rank(L)≤24. Đặt z=HT1, P=zzᵀ/(zᵀz) nếu z khác 0 và P=0 nếu z bằng 0. Phân rã chính xác L=L₁+L₂ với L₁=sym(UᵀPD), L₂=sym(Uᵀ(H−P)D). Nếu mọi head chỉ thay đổi theo cùng một bản đồ vị trí sau chuẩn hóa thì L₂ bằng 0. L₁ có rank tối đa 2. Phép tách không phụ thuộc thứ tự patch và chưa kiểm tra hình dạng hình học cụ thể.

Giữ cố định A+B+G. Đo thêm lần lượt L₁, L₂ và đối chiếu với hai đầu có sẵn là A+B+G và R. Tính tác dụng trung bình theo hai thứ tự, hiệu và tương tác. Giả thuyết L₂ chiếm ưu thế khi chênh tác dụng L₂ trừ L₁ trên mAP dương qua CI, L₂ dương cả hai thứ tự và tăng tỷ lệ thắng nguồn qua CI. Báo tỷ lệ năng lượng ở hướng z của HU cho từng miền và kiểm tra sai số trên mọi ảnh. Bootstrap ghép 25 lớp, 5.000 lần seed 42. Loại cấu hình dưới 71,39 hoặc không vượt R và CR qua CI. Không chọn head hay điều chỉnh trọng số.

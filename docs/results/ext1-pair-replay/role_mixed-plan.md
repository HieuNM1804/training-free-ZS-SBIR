# Phần chung giúp nhờ tự tích, tích chéo hay chuẩn hóa?

18/12/2026 · research/patch-head-dependence · e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Chỉ Ext‑1 phát triển. Tiếp [phép tách value](role_carrier.md), [tách theo head](role_coaddress.md) và [moment R](radial.md). Khác [phép thử độc lập](avnull.md), giữ nguyên cặp attention và value. Chỉ thay đổi cách phân bổ phần chung trong cùng moment R. Giữ nguyên RGB, CLIP, 49 patch và mọi bản trùng, không thêm nhánh.

Gọi m=u+d như role_carrier. Với mẫu số cᵢ=‖mᵢ‖, viết T=A+B+X, lần lượt là tổng các tự tích dᵢdᵢᵀ, uᵢuᵢᵀ và các tích chéo dᵢuᵢᵀ+uᵢdᵢᵀ, đều chia cho cᵢ trước khi cộng. Kiểm đẳng thức mọi ảnh. Dùng lại D (chỉ d và mẫu ‖d‖) và R đã đo. Đo A, A+B và A+X trên hai miền cùng lúc, cùng căn có dấu, chuẩn hóa, cosine và evaluator. A+X không nhất thiết bán xác định dương. Không có hệ số.

Tách R−D thành thay mẫu D→A, ảnh hưởng B và X trung bình theo cả hai thứ tự bật sau khi mẫu cố định. Giả thuyết X có tác dụng lớn hơn B và mẫu trên mAP, X giúp ở cả hai thứ tự và thắng nguồn tăng qua CI. Bootstrap ghép 25 lớp 5.000 lần seed 42 cố định gallery. Báo cả hiệu ứng tương tác. Loại cấu hình không hơn R và CR qua CI hoặc kém 71,39. Không tinh chỉnh biến thể thất bại. Không suy ra cơ chế pixel từ phân rã đại số.

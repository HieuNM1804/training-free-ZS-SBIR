# Cường độ đóng góp và vị trí nhận khối lượng trong moment photo

18/12/2026. `research/photo-moment-bisector`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4. Chỉ Sketchy Ext‑1 phát triển. Ablation của [phép chia b](mass_swap.md) và [độ tập trung](mass_flat.md), kế thừa bilinear pooling của Lin và cộng sự ICCV 2015. Không đề xuất thêm cách chấm cho benchmark. Không thay ảnh hay patch, chỉ can thiệp vào hệ số khi phân rã moment.

Viết uᵢ=mᵢ/||mᵢ||. Mỗi uᵢuᵢᵀ có chuẩn Frobenius 1. Khối lượng thực trước căn là eᵢ=||mᵢ||² ở G, tᵢ=eᵢ/bᵢ ở C. Giữ nguyên uᵢ và sketch C. Thiết kế 2×2, yếu tố thứ nhất là dãy khối lượng sau sắp xếp, yếu tố thứ hai là thứ tự vị trí. Chuyển đúng đa tập e sang thứ tự t, và chuyển đúng đa tập t sang thứ tự e. Hai đầu là G và C trong lượt cùng mã. Kiểm số hòa và tái tạo hai đầu trên đặc trưng photo, giữ tất cả 17.100 ảnh. Không dùng biến đổi dữ liệu hay xem nhãn khi trích đặc trưng.

Bootstrap ghép theo 25 lớp, 5.000 lần seed 42. Chỉ kết luận đổi vị trí tạo lợi ích riêng nếu cả hai chênh thay thứ tự có cận dưới dương, và tương tự với dãy độ lớn. Tách tương tác và so hiệu ứng hai yếu tố bằng chênh hai ô chéo. Không chọn biến thể theo điểm. Chỉ là kiểm tra trung gian đại số, chưa phân biệt được nền và nội dung thật của patch.

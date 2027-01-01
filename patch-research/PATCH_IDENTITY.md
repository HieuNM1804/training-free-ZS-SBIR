# Có cần đúng từng token sketch để đạt trần chọn một patch?

## Kế hoạch sau các thí nghiệm với gallery

Hình học của tập vector là một giải thích cạnh tranh với giả thuyết có một patch mang ngữ nghĩa riêng. [Phép xoay cũ](README.md) giữ ma trận Gram giữa patch, nhưng thay đổi các hướng biến thiên so với gallery. Bộ chọn 12/200/400 có thể tận dụng các hướng đó dù từng token không có vai trò đặc biệt. Đối chứng mới giữ phân bố điểm tới bậc hai **trên chính gallery**, kể cả cấu trúc hiệp phương sai giữa mọi cặp photo. Đây là thử nghiệm chẩn đoán, không phải phương pháp suy luận mới.

Cho P gồm 49 hàng patch đơn vị trong không gian FP, f là FP sketch đơn vị và G gồm các photo FP đơn vị. Đặt a = Pf và S = PGᵀ. Với từng sketch, tạo biến đổi trực giao O trên 49 hàng, giữ cố định hai vector 1 và a. Dùng quay Haar trong không gian trực giao với chúng, ba seed 42, 43, 44. Đối chứng là OP. Các tọa độ với f, tổng hàng và ma trận PᵀP bất biến. Suy ra S và OS có cùng trung bình theo hàng và SᵀS = (OS)ᵀOS. Đối chứng không giữ chuẩn mỗi hàng. Dùng điểm thô cho xếp hạng từng hàng vì chia cho chuẩn dương không đổi thứ hạng. Dùng đúng 12 chỉ số của P gốc cho bộ chọn 12/200/400 và chuẩn hóa điểm chọn theo độ lệch chuẩn của từng hàng như cũ. Cố định 12 chỉ số tránh nhầm chuẩn hàng với cơ chế lọc. Biến đổi không tương ứng với một ảnh tự nhiên. Không giả định token CLIP có tính hoán đổi thống kê.

**Hai dự đoán** được đo trước khi phát triển một bộ chọn khác. H1, nếu các hàng thật có giá trị đặc biệt, trần chọn theo nhãn trong 49 hàng và quyền giữ FP phải cao hơn trần của các hàng tổ hợp. H2, nếu bộ chọn hiện tại truy cập được phần đó, nó phải hơn đối chứng sau khi chọn lại. Tính chênh lệch thật trừ trung bình ba seed và khoảng bootstrap 95% theo lớp trên từng split, 10.000 lần với seed 42. Đo riêng nhóm khó đã cố định bằng FP và ghi cả trần từng seed. Dùng toàn bộ 14.179 và 12.694 sketch. Không dùng trần làm kết quả phương pháp.

Cần cận dưới của chênh lệch H1 vượt 1 điểm trên cả hai split để ưu tiên tìm token nguyên vẹn cho một lợi ích lớn hơn moment bậc hai. Ngưỡng này là tiêu chí chọn hướng. Nếu cận trên dưới 1 trên cả hai, chuyển sang nghiên cứu thông tin tập hợp. Trường hợp khác chưa phân định. Đọc H2 độc lập, không loại trừ trường hợp các hàng thật dễ chọn hơn dù trần thấp hơn. Tránh suy diễn rằng một hàng tốt tương ứng với một bộ phận vật thể.

Hai split đã được dùng nhiều lần. Đây là một đối chứng mới trên dữ liệu phát triển. Mọi quyết định về khả năng công bố còn phải đối chiếu với cách đọc QG và các phương pháp có cùng tài nguyên.

## Kết quả sơ bộ

Kế hoạch ở `a7f6468a`. Điểm của các phép trộn là trung bình ba lần. Chênh lệch và khoảng 95% lấy trên cùng sketch, lấy mẫu lại theo lớp. H1 cho phép dùng nhãn để tính trần. H2 dùng bộ chọn 12/200/400. Cả hai dùng điểm ảnh với ảnh.

| Split | Đo lường | Patch gốc | Trộn | Hiệu [95%] | Hiệu nhóm khó |
|---|---|---:|---:|---:|---:|
| Ext-1 | H1 | 83.270 | 79.130 | +4.141 [+3.096, +5.255] | +10.133 |
| Ext-1 | H2 | 74.358 | 71.533 | +2.824 [+2.085, +3.665] | +1.036 |
| Ext-1 | MEAN | 19.944 | 23.243 | -3.298 [-3.749, -2.852] | -0.339 |
| Ext-2 | H1 | 86.000 | 81.728 | +4.272 [+2.985, +5.678] | +8.993 |
| Ext-2 | H2 | 69.795 | 67.427 | +2.368 [+1.155, +3.590] | +1.724 |
| Ext-2 | MEAN | 21.366 | 23.347 | -1.981 [-2.613, -1.262] | -0.033 |

MEAN là AP kỳ vọng khi chọn đều một trong 49 hàng. Trần của hàng gốc cao hơn nhưng trung bình thấp hơn. Nhóm khó gồm 3.158 và 4.407 sketch có dưới 100 ảnh đúng trong 200 ảnh đầu của FP trừ trung bình. [Kết quả Ext-1](patchstudy/ce_moments_1.json) · [Ext-2](patchstudy/ce_moments_2.json) · [Mã](patchstudy/ce_moments.py)

## Đối chứng chặt hơn, kế hoạch sau kết quả sơ bộ

Phép trộn trên giữ tích vô hướng với f nhưng chuẩn hàng thay đổi. Vì vậy góc thực với FP có thể khác. Cần giữ đồng thời từng chuẩn hàng, a, trung bình và hiệp phương sai. Từ các phép trộn với cùng ba seed, tìm phép quay gần đó trong không gian bù để khôi phục cả 49 chuẩn. Kiểm tra bằng các lỗi số học và đo độ thay đổi thực sự của hàng so với hàng gốc. Nếu không hội tụ, báo thất bại thay vì lọc sketch. Đánh giá H1 và H2 như trước. Cùng tiêu chí cận dưới H1 lớn hơn một điểm ở cả hai split. Phép chiếu trở lại tập ràng buộc không còn là lấy mẫu Haar. Việc thay đổi hướng sau khi giữ các đại lượng trên vẫn có thể phá cấu trúc chung của CLIP, nên không diễn giải chênh lệch thành bằng chứng nhận biết bộ phận.

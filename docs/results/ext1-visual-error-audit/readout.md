# Điều gì trong đầu đọc cuối kéo lệch hướng?

**Quan sát riêng trên Sketchy Ext‑1.** Khi tách đầu đọc gốc thành ba phần, phần trung bình đều trên 49 patch của sketch đóng góp 32,31% biên phân lớp và 60,18% biên của cặp đảo hạng. Nó cũng là phần duy nhất đồng thời thỏa hai điều kiện trong [kế hoạch](readout-protocol.md). Không xóa head dựa trên thống kê test.

| Phần của đầu đọc | Δ biên do hướng, hai miền | Tỷ trọng biên phân lớp phía sketch | Tỷ trọng biên cặp đảo phía sketch | Tỷ trọng ở cặp đảo trừ phân lớp [khoảng đồng thời] |
|---|---:|---:|---:|---:|
| U · Đọc đều | −0,08521 | 32,31% | 60,18% | **+27,87 [+10,45, +46,76]** |
| S · Ưu tiên vị trí chung | +0,00894 | 50,06% | 25,36% | −24,70 [−42,01, −9,41] |
| H · Khác biệt riêng của head | −0,00472 | 17,63% | 14,46% | −3,17 [−10,28, +3,58] |

**Cách đọc cột hướng.** Với mỗi ảnh, tính U, S, H trước chuẩn hóa rồi chia tất cả cho cùng chuẩn của vector gốc. Tính trung bình từng thành phần ở mỗi lớp trong hai nửa nguồn như [phép đo trước](disjoint.md), trừ tâm và chia cho chuẩn của trung bình đầy đủ sau định tâm. So hướng sketch với hướng photo qua tương phản photo đúng lớp trừ sai lớp của 14.600 ảnh ngoài các nguồn vẽ. Dùng trung bình hai độ dài tâm gốc làm hệ số. Các hạng có dấu cộng lại thành −0,08098, trùng với phép đo độc lập trên toàn bộ 5.000 lượt bootstrap. Khoảng đồng thời cho U là [−0,09526, −0,06796]. Độ lớn của U vượt tổng ròng vì S bù lại một phần. Δ so sánh hai miền, tự nó không xác định nên can thiệp phía nào.

**Cách đọc ba cột sau.** Tách cosine mỗi cặp thành 3 × 3 tích. Cộng từng hàng để đo phía sketch trong khi vẫn dùng đầy đủ tín hiệu photo. Biên phân lớp là cosine với photo cùng lớp khác nguồn trừ cosine với photo sai lớp. Biên cặp đảo là sai trừ đúng trên những cặp thực sự bị đảo, có trọng số bằng đóng góp vào mất AP. Mỗi tỷ phần là tỷ số hai trung bình. 60,18% không phải tỷ lệ số lỗi hay mức mAP có thể lấy lại. Dùng đầy đủ 14.179 truy vấn và 17.100 photo. Tại phía photo, U có chênh tỷ trọng +12,36 điểm với khoảng Bonferroni tương ứng [−2,86, +30,32], một kiểm tra phụ.

**Giới hạn.** U là phần trung bình của các value đã đi qua 11 block nên có thể chứa nhiều thông tin về lớp. Không thể coi U là nền trắng hay nhiễu. S và H không tách rời hoàn toàn ý nghĩa của nội dung và vị trí. Các kết quả là quy trách nhiệm đại số tại điểm làm việc hiện tại. Để xét nguyên nhân cần thay đổi tín hiệu rồi chấm lại theo [kế hoạch riêng](dc-protocol.md).

Dùng 5.000 lần tái lấy mẫu ghép cặp 25 lớp, seed 42, giữ các đối tượng tham chiếu. Sáu kiểm tra chính gồm ba chênh lệch do hướng và ba chênh tỷ trọng phía sketch. Các khoảng đồng thời lấy hai phân vị 0,025/6 và 1−0,025/6 cho từng phép đo. Hiệu chỉnh này chỉ áp dụng cho sáu kiểm tra tại đây. Nghiên cứu toàn bộ vẫn là thăm dò. Đã kiểm tra vector mỗi ảnh tái lập sai số tối đa dưới 1,32 × 10⁻⁷. Chi phí mất AP từng truy vấn trùng tệp phân rã theo head.

[Bảng kiểm tra](readout-tests.csv) · [Đóng góp cả hai phía](readout-parts.csv) · [Kết quả gốc và mã băm](results/readout-parts.json) · [Tách tín hiệu](../../../experiments/ext1_visual_error_audit/readout_parts.py) · [Xếp hạng gốc](../../../experiments/ext1_visual_error_audit/readout_accounting.py) · [Thống kê](../../../experiments/ext1_visual_error_audit/readout_report.py)

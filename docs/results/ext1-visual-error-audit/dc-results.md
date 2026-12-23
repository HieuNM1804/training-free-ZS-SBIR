# Độ chọn lọc của từng head có giúp truy hồi không?

**Loại ứng viên theo ngưỡng đã khóa.** Ứng viên chỉ sửa phía sketch đạt 70,109 mAP trên Sketchy Ext‑1. Tăng 0,950 [0,458, 1,455] điểm so với fixed-prefix zero-data. So với mốc 69,389 dùng chuẩn hóa từ ảnh seen, chênh lệch là +0,720 [−2,106, +3,829]. Chưa đạt 71,39. [Kế hoạch và công thức](dc-protocol.md) đã tách rõ các đối chứng.

| Phép đọc | mAP | P@100 | Đúng ảnh nguồn trong top 10 (%) | Δ mAP so với fixed-prefix [95%] |
|---|---:|---:|---:|---:|
| Giữ nguyên | 69,159 | 76,854 | 3,759 | 0 |
| Sketch bỏ hẳn phần đều | 70,177 | 77,952 | 3,209 | +1,018 [−0,579, +2,568] |
| Sketch dùng hệ số chung của ảnh | 70,084 | 77,544 | 3,674 | +0,925 [+0,488, +1,378] |
| **Sketch dùng hệ số riêng của head** | **70,109** | **77,541** | **3,548** | **+0,950 [+0,458, +1,455]** |
| Chỉ sửa photo | 69,149 | 76,885 | 3,752 | −0,010 [−0,420, +0,435] |
| Sửa cả hai phía | 69,800 | 77,339 | 3,703 | +0,641 [−0,010, +1,341] |

## Điều được kiểm chứng

[Phân rã ban đầu](readout.md) xác định phần đọc đều ở sketch gắn với độ lệch hướng và xếp sai. Giảm phần này trong khi giữ nguyên chênh lệch giữa các patch có thể giúp truy hồi theo lớp. Điểm cao nhất trong bảng thuộc về một đối chứng đã quy định trước. Không đổi vai trò của đối chứng sau khi có điểm.

- **Từng head so với một hệ số chung cho ảnh.** Chênh lệch +0,024 [−0,126, +0,183]. Từng head so với bỏ hẳn phần đều là −0,068 [−1,174, +1,093]. Chưa có bằng chứng cho việc thêm độ phức tạp ở mức head.
- **Vai trò hai miền.** Sửa sketch tốt hơn chỉ sửa photo +0,959 [0,409, 1,487]. So với sửa cả hai miền chênh +0,309 [−0,189, +0,723]. Không đủ cơ sở nói sửa sketch luôn tốt hơn sửa cả hai.
- **So với ứng viên trước.** Chênh lệch +0,087 [−0,623, +0,804] với phương pháp dựa vào đáp ứng của trọng số đạt 70,022. Chênh lệch với B1 đúng prompt là +1,306 [−2,836, +6,330]. Không có phép cộng điểm với B1. [Bảng chín ứng viên đã khóa](candidates-09.csv) chỉ tính ứng viên chính ở mỗi thí nghiệm, không chọn đối chứng theo kết quả.

**Tìm đúng nguồn.** So với fixed-prefix, ứng viên làm tỷ lệ tìm đúng ảnh nguồn trong top 10 giảm 0,212 điểm phần trăm [−0,364, −0,049] trong khi mAP tăng. Với đối chứng xóa hẳn U, chỉ số nguồn giảm 0,550 [−0,953, −0,194]. Điều này phù hợp với việc U giữ một phần tín hiệu riêng từng ảnh. Không kết luận trực tiếp phần giảm đó gây ra mức tăng mAP.

**Tính mới.** Tách phần đồng đều đã có trong [AttnScale](https://arxiv.org/pdf/2203.05962). [DIH-CLIP](https://openaccess.thecvf.com/content/ICCV2025/papers/Duan_DIH-CLIP_Unleashing_the_Diversity_of_Multi-Head_Self-Attention_for_Training-Free_Open-Vocabulary_ICCV_2025_paper.pdf) dùng entropy để chọn head cho phân đoạn. Điểm khác được thử ở đây là giữ phần chênh không gian và thay riêng hệ số của phần đều bằng tỷ lệ năng lượng chọn lọc của head trên ảnh. Kết quả không quy được lợi ích cho thay đổi riêng từng head. Dừng hướng này. Không chỉnh tiếp mức trừ hoặc số mũ.

## Dữ liệu và kiểm tra

Kaggle 2 × Tesla T4, nhánh research/selective-dc-readout. Mã nền e04f01ef40504c31c564b8cfdf6853175ac83488. Không học, không sử dụng text hoặc ảnh tham chiếu trong mã hóa. Hệ số trung bình 0,67234 cho sketch và 0,64582 cho photo. Mọi ảnh được xử lý riêng. Không ảnh nào phải dùng đường dự phòng do chuẩn bằng 0. 14.179 truy vấn, 17.100 photo gồm cả ảnh trùng. Đã kiểm tra mẫu attention đều, dồn một ô, hệ số chung giữ cùng khối lượng, tính độc lập ảnh và khai triển tương đương trên value. Sai số tọa độ cực đại khi tái lập fixed-prefix dưới 1,42 × 10⁻⁷. AP, P@100 và số ảnh đứng trước hoặc hòa điểm với nguồn trùng từng truy vấn.

Các khoảng bootstrap 95% ghép cặp theo 25 lớp, 5.000 lượt, seed 42, có điều kiện trên gallery cố định. Đây là phát triển, chưa hiệu chỉnh cho việc đã khảo sát nhiều hướng. Quá trình mã hóa không dùng AP hoặc các ma trận trung bình lớp.

[Điểm](dc.csv) · [Chênh lệch](dc-contrasts.csv) · [Tạo biểu diễn](../../../experiments/ext1_visual_error_audit/mvp/dc.py) · [Chấm](../../../experiments/ext1_visual_error_audit/mvp/dc_eval.py) · [Đối chiếu](../../../experiments/ext1_visual_error_audit/dc_report.py) · [Bản kê gốc](results/dc-base.json) · [Bản kê can thiệp](results/dc-transfer.json)

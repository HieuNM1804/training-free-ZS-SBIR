# Tìm đúng ảnh nguồn và tìm đúng lớp

**Kết quả quan trọng.** Hướng so khớp vị trí làm mAP theo lớp giảm 15,99 điểm nhưng tăng hơn gấp đôi tần suất tìm đúng ảnh nguồn trong top 10 khi chỉ so với photo cùng lớp. Thu hẹp khoảng cách giữa hai miền, phân biệt ảnh cụ thể và nhận dạng lớp là ba mục tiêu khác nhau.

Đây là phép phân tích **sau khi chấm**, không dùng để tính điểm retrieval. Ứng với mỗi sketch, lấy tất cả photo trong lớp của sketch đó và đo hạng của photo nguồn trong tập này. Giữ mọi ảnh trùng và chia đều xác suất khi có đồng hạng ở biên top-k. Cột “thắng một ảnh khác” là xác suất ảnh nguồn xếp trên một photo khác cùng lớp chọn đều, tính nửa điểm cho trường hợp bằng nhau.

| Biểu diễn | mAP toàn gallery | Cosine với ảnh nguồn | Thắng một ảnh khác cùng lớp | Đúng nguồn @1 trong lớp | Đúng nguồn @10 trong lớp |
|---|---:|---:|---:|---:|---:|
| Fixed-prefix zero-data | 69,159 | 0,4921 | 62,94% | 0,69% | 5,11% |
| Giới hạn độ phủ sketch | 69,989 | 0,4909 | 63,04% | 0,69% | 5,01% |
| Chiếu bỏ trục chi tiết photo | 65,436 | 0,4521 | 61,22% | 0,51% | 4,46% |
| So khớp trường cục bộ | 53,165 | 0,1865 | **71,21%** | **1,51%** | **10,62%** |
| Số ô phẳng lặp ở block 11 | 68,173 | 0,4728 | 62,97% | 0,68% | 5,19% |

Đối chiếu ghép cặp với fixed-prefix trên 25 cụm lớp, 5.000 lượt, seed 42. Với trường cục bộ, tỷ lệ thắng một photo khác tăng **8,28 điểm phần trăm** [6,31, 10,35]. Đúng nguồn @10 trong lớp tăng **5,51 điểm phần trăm** [3,82, 7,34]. Ngược lại, khi giới hạn độ phủ sketch, thay đổi @10 là −0,11 [−0,25, +0,02]. Không có bằng chứng rõ về cải thiện hạng ảnh nguồn của phương án tốt nhất theo mAP trong ba đề xuất đầu.

Hai vector thuộc những không gian khác nhau có phân bố cosine khác nhau. Cosine tuyệt đối không phải thước đo đủ để đánh giá mức phân biệt. Tỷ lệ @10 ở bảng này điều kiện trên lớp thật, nên không dùng như Recall@10 trên toàn gallery hay kết quả FG-SBIR công bố. Tất cả gallery đầy đủ chỉ được chấm mAP theo lớp như trước.

## Kiểm chứng

Trong lần tái chạy, cả sáu tệp tensor và danh sách ảnh của cả hai miền đều khớp SHA-256 từ phiên trước. [Mã đo](../../../experiments/ext1_visual_error_audit/source_discrimination.py) và [kiểm tra](../../../experiments/ext1_visual_error_audit/source_report.py) đối chiếu định danh của 14.179 truy vấn, 17.100 photo và các mốc gốc. [Bảng số](results/source-discrimination.npz) có thể phân tích trên CPU theo [hướng dẫn khôi phục](restore.md).

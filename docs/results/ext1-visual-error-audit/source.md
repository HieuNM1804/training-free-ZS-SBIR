# Tìm đúng ảnh nguồn và tìm đúng lớp

**Kết quả quan trọng.** Hướng so khớp vị trí làm mAP theo lớp giảm 15,99 điểm nhưng tăng hơn gấp đôi tần suất tìm đúng ảnh nguồn trong top 10 khi chỉ so với photo cùng lớp. Thu hẹp khoảng cách giữa hai miền, phân biệt ảnh cụ thể và nhận dạng lớp là ba mục tiêu khác nhau.

## Kiểm tra với đủ 17.100 photo

[Đã chạy lại](../../../experiments/ext1_visual_error_audit/full_source.py) trên 242.460.900 cặp cho từng biểu diễn. Không dùng tên lớp để giới hạn tìm kiếm. Hạng nguồn được xác định bằng số photo có cosine cao hơn. Nếu có đồng hạng, chia đều xác suất ở biên top-k. Có 3 truy vấn đồng hạng với nguồn ở baseline và 1 ở đối sánh vị trí. [Mã kiểm tra](../../../experiments/ext1_visual_error_audit/full_report.py) xác nhận AP và P@100 từng truy vấn khớp với hai lượt chấm chính thức đến $10^{-6}$. Giữ nguyên cả những trường hợp khó.

| Chỉ số trên cùng gallery | Fixed-prefix | Đối sánh vị trí | Δ [95%] |
|---|---:|---:|---:|
| mAP theo lớp | 69,159 | 53,165 | −15,994 [−19,207, −12,587] |
| P@100 theo lớp | 76,85 | 74,29 | −2,57 [−5,08, −0,14] |
| Ảnh nguồn @1 | 0,47% | 1,09% | +0,62 [0,29, 0,97] |
| Ảnh nguồn @10 | **3,76%** | **7,98%** | **+4,22 [2,84, 5,74]** |
| Ảnh nguồn @100 | 23,20% | 34,54% | +11,35 [8,63, 14,33] |
| Số photo cùng lớp xếp trước nguồn, trung bình | 253,67 | 195,58 | −58,09 [−73,56, −43,33] |
| Số photo khác lớp xếp trước nguồn, trung bình | 703,28 | 875,57 | +172,29 [21,94, 324,39] |

Hạng trung vị của nguồn cải thiện từ 306 lên 207. Số ảnh đứng trước nguồn trung bình tăng 114,20 [−39,59, +266,86], nên chưa có bằng chứng về cải thiện hạng trung bình trên toàn gallery. Hình mẫu này tương thích với việc giúp nhiều trường hợp xếp đầu và làm nặng thêm phần đuôi. Không suy ra người vẽ chọn tư thế là nguyên nhân duy nhất.

Có **21/25 lớp** đồng thời tăng tỷ lệ tìm nguồn @10 và giảm AP theo lớp. Khi đếm ở cấp truy vấn, 815 sketch vừa cải thiện tín dụng top 10 vừa giảm AP. Toàn bộ kết quả ở [full-source.csv](full-source.csv). Đây là phép kiểm tra ảnh nguồn nội bộ, chưa phải kết quả theo một protocol FG-SBIR độc lập.

## Chỉ so với photo cùng lớp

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

### Kết quả ghép cặp theo truy vấn

Ở 22/25 lớp, AP theo lớp giảm và tỷ lệ tìm đúng ảnh nguồn trong top 10 của lớp tăng. Hai hiệu ứng không nhất thiết xuất hiện trên cùng một sketch. Có 1.001/14.179 truy vấn đồng thời giảm AP và tăng điểm top 10. Xét chỉ số hạng liên tục hơn, 8.217/14.179 truy vấn có AP giảm và hạng tương đối của ảnh nguồn trong lớp tốt lên, tương ứng 57,95% [51,82, 63,50].

[Mở biểu đồ tương tác](source.html) để xem riêng từng lớp. Có thể đổi chỉ số, đổi phép thử và sắp xếp kết quả. [Bảng số](source-by-class.csv) chứa cả 25 lớp cho 4 phép thử trong lớp và đối sánh vị trí trên toàn gallery.

## Kiểm chứng

Trong lần tái chạy, cả sáu tệp tensor và danh sách ảnh của cả hai miền đều khớp SHA-256 từ phiên trước. [Mã đo](../../../experiments/ext1_visual_error_audit/source_discrimination.py) và [kiểm tra](../../../experiments/ext1_visual_error_audit/source_report.py) đối chiếu định danh của 14.179 truy vấn, 17.100 photo và các mốc gốc. [Bảng số](results/source-discrimination.npz) có thể phân tích trên CPU theo [hướng dẫn khôi phục](restore.md).

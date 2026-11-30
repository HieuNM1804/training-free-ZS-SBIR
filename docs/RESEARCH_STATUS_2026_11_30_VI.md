# Trạng thái nghiên cứu ngày 30/11/2026

**Chưa đạt mục tiêu contribution mới.** Không có kết quả nào dưới đây đủ để gọi là method mới giải quyết cross-domain. Tất cả tính toán, inference và kiểm chứng chạy trên Kaggle offline; không gradient, training hoặc cập nhật tham số. Local chỉ chuẩn bị mã, chuyển file, đọc kết quả và lưu Git. Không push hoặc publish.

Đối chứng đã xác nhận trên toàn bộ benchmark vẫn là independent Bayesian cut: **80,784 / 78,748 / 77,305**, so với semantic **75,342 / 72,687 / 73,459**. Tăng **5,442 / 6,061 / 3,845** điểm, nhưng novelty thấp và chưa đạt TU. Không ghép các cấu hình tốt nhất theo dataset. [Xác nhận đầy đủ](INDEPENDENT_CUT_RESULTS_VI.md).

Các thí nghiệm mới dùng cùng pilot 768 query, gallery đầy đủ. Không so trực tiếp các số pilot với bảng full ở trên.

| Điều kiện | Ext-1 | Ext-2 mAP@200 | TU |
|---|---:|---:|---:|
| Semantic pilot | 74,054 | 74,645 | 72,019 |
| Cut cố định, 601 từ | 81,366 | 79,907 | 76,257 |
| Cut cố định, 20.558 từ | 85,423 | 76,099 | 78,369 |
| SCD: tên duy nhất mỗi cụm | 81,484 | 72,970 | 76,719 |
| Tên được photo bỏ phiếu cao nhất | 82,346 | 75,303 | 77,501 |
| ZLaP: graph chung, semantic readout | 63,524 | 63,873 | 60,675 |
| CHiLS: parent và child | 73,314 | 70,102 | 71,767 |
| Cut với atom mịn hơn | 81,670 | 78,810 | 77,037 |

[SCD](SCD_NAMING_RESULTS.md), [ZLaP](ZLAP_SBIR_RESULTS.md) và [CHiLS](CHILS_SBIR_RESULTS.md) là thích nghi một phần của prior art, đã đánh dấu novelty thấp. Các hàm tác giả tương ứng được chạy trên fixture để đối chiếu; không tuyên bố tái lập toàn bộ paper. ZLaP dùng chuỗi Neumann nhân ma trận thưa, không dùng solver gradient.

Từ điển lớn chưa giải quyết ổn định cạnh tranh khái niệm: tăng ở Ext-1/TU nhưng giảm Ext-2. Đổi nguồn đề cử tên sang sketch, lấy giao hoặc hợp cũng không cải thiện nhất quán. WordNet nhận ra quan hệ tên tốt hơn so khớp chuỗi, nhưng kém semantic hiện có trên cùng nhóm được ánh xạ. [Từ điển](DICTIONARY_PARTITION_RESULTS.md) · [Nguồn tên](NAMING_DOMAIN_RESULTS.md) · [Taxonomy](TAXONOMIC_NAMING_RESULTS.md).

Chẩn đoán có nhãn cho thấy nhóm sketch lẫn lớp nhiều hơn nhóm photo. Histogram lớp thật trong nhóm chỉ đạt 87,013 / 82,115 / 83,326; đây là oracle, không phải method hay upper bound mAP. Cho cây cắt tới atom mịn cải thiện purity và likelihood nhưng không cải thiện retrieval nhất quán. Vì vậy, tối ưu tốt hơn cùng giả định gom nhóm chưa đủ. [Oracle](PARTITION_INFORMATION_RESULTS.md) · [Atom mịn](FINE_PARTITION_RESULTS.md).

Khoảng trống cần giải quyết là suy ra khái niệm chung khi bằng chứng của sketch mơ hồ và sai lệch theo từng mẫu. Các phép thử hiện tại chưa xác định được cơ chế không nhãn sửa được điều đó. Cần một giả thuyết mới có phép kiểm định phân biệt với làm trơn, đổi từ điển và thay nhiệt độ; chưa có cơ sở chọn một candidate đáp ứng yêu cầu này. Mục tiêu nghiên cứu vẫn mở.
Bổ sung kiểm chứng với encoder độc lập: đã chuyển checkpoint DINOv2 ViT-S/14 công khai vào Kaggle offline bằng các phần file có mã băm. DINO có neighborhood photo tốt hơn CLIP visual trên pilot, nhưng cross-domain yếu hơn semantic. Dùng DINO chỉ để thay nguồn láng giềng của donor64 rồi xác nhận toàn bộ query đạt **80,512 / 75,952 / 78,255**. Mức tăng riêng so với CLIP donor64 chỉ **0,375 / 0,224 / 0,123** điểm; cả ba khoảng bootstrap theo lớp đều chứa 0. Đây là prior-art control novelty thấp, không phải contribution mới. [Encoder độc lập](INDEPENDENT_ENCODER_RESULTS.md) · [Neighborhood](ENCODER_NEIGHBORHOOD_RESULTS.md) · [Xác nhận đầy đủ](INDEPENDENT_PHOTO_MEMORY_RESULTS.md).

Hai GPU T4 đã hoàn thành các worker của lượt kiểm chứng này. Mọi số liệu full được tái lập với evaluator độc lập; pilot không thay thế full. Mục tiêu methodological novelty và cấu hình chung khoảng 80/77/80 vẫn chưa đạt. Không có căn cứ để nâng các đối chứng này thành contribution của paper.
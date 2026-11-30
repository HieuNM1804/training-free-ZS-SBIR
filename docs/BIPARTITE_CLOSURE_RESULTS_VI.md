# Partition chung qua láng giềng xuyên miền chưa vượt đối chứng ổn định

Đối chứng novelty thấp, transductive, không phải contribution. Từ FINCH level0 của hai miền, mọi nhóm trỏ tới nhóm semantic gần nhất ở miền đối diện; weak connected components xác định partition chung. Không gradient, training hoặc cập nhật CLIP.

| Pilot 768 query | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Semantic | 74,054 | 74,645 | 72,019 |
| FINCH level0 | 77,898 | 77,323 | 76,083 |
| Bipartite closure | 76,014 | 74,989 | 76,915 |
| Chỉ cạnh tương hỗ | 74,054 | 74,646 | 72,020 |
| Hoán vị đầu mút photo | 33,944 | 66,702 | 29,904 |

Closure tăng +1,960/+0,345/+4,895 điểm so với semantic, nhưng thấp hơn level0 ở hai split Sketchy. Không đạt cải thiện ổn định để phát triển. Không bổ sung ngưỡng hoặc phối hợp donor64 nhằm gọi tổ hợp này là contribution.

Đồ thị có 75/67/46 thành phần, mỗi thành phần chứa đúng một cặp tương hỗ. Purity chung là 86,93%/82,86%/88,77%, còn BCubed precision là 77,83%/72,42%/82,90%. Cạnh tương hỗ riêng lẻ tác động rất ít query vì phần lớn nhóm không có kết nối xuyên miền trực tiếp. Hoán vị giữ cấu trúc đồ thị và số nhóm nhưng không giữ số ảnh trong mỗi thành phần vì các nhóm ban đầu khác kích thước.

Tất cả chấm trên Kaggle offline hai T4, đầy đủ gallery. Baseline và level0 khớp AP archive trước chính xác; mọi AP/precision khớp evaluator gốc trong2e-6. Relabeling graph được xác minh; số thành phần bằng số cặp tương hỗ; hash nguồn khớp manifest. Nhãn chỉ dùng cho quality và evaluator, không tham gia tạo nhóm hoặc đồ thị.

[Protocol](BIPARTITE_CLOSURE_PROTOCOL.md) · [Kiểm chứng](results/bipartite-closure/remote-snapshot/verification.json). SHA-256 archive: `33aa9e77ad99a6580feabee796c3e562ffd33229bf4708a64d5b8ad8dea21b5e`.

# Suy luận chung chưa cho lợi ích riêng ổn định

Đối chứng novelty thấp, transductive, không phải contribution. Hai cây FINCH dùng các node đầu tiên có tối đa128 nhóm làm atoms. Suy luận phân hoạch và ghép cặp đồng thời bằng finite-mixture evidence của601 text prototypes đóng băng; không fit tham số, gradient hoặc training. Nhãn chỉ dùng cho evaluator/quality.

| Pilot768, toàn gallery | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Semantic | 74,054 | 74,645 | 72,019 |
| Atom partition, semantic group score | 80,207 | 78,172 | 75,818 |
| Independent cut, semantic group score | 81,366 | 79,907 | 76,257 |
| Coupled cut, ưu tiên nhóm cứng | 73,450 | 72,784 | 74,291 |
| Hoán vị trục từ, ưu tiên nhóm cứng | 54,050 | 32,369 | 45,250 |

Sau kết quả chính, thêm chẩn đoán giữ nguyên partition nhưng dùng cùng semantic group score cho các phương án:

| Readout đồng nhất | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| Independent | 81,366 | 79,907 | 76,257 |
| Coupled | 81,067 | 80,117 | 76,331 |
| Coupled, trục từ hoán vị khi suy luận | 80,538 | 76,699 | 75,640 |

Không thể quy mức giảm lớn ở protocol chính chỉ cho partition: quy tắc ưu tiên cứng có tác động đáng kể. Khi readout giống nhau, coupled so với independent chỉ −0,298/+0,210/+0,074 điểm. Không có lợi ích riêng ổn định để chọn làm contribution. Readout follow-up là chẩn đoán sau kết quả, không được trình bày như cấu hình đã khóa trước.

Các solver đều status0, gap0 theo dung sai đã đặt. Kiểm chứng độc lập bằng torch logsumexp khớp objective trong1,46e-11; mọi atom được phủ đúng một lần. Fixture liệt kê mọi trạng thái nhỏ khớp MAP; offset theo ảnh không đổi nghiệm. AP/precision đối chiếu evaluator gốc trong2e-6; baseline và các hàng readout cũ khớp archive. Đó là kiểm chứng objective rời rạc đã đặt, không phải chứng minh objective mô hình hóa đúng lớp thật.

Toàn bộ chạy Kaggle offline, hai T4; local chỉ chuẩn bị nguồn, chuyển artifact và Git. Không chạy full benchmark cho cơ chế coupled khi chưa có bằng chứng contribution. [Protocol](COUPLED_TREE_PROTOCOL.md) · [Verification](results/coupled-tree/remote-snapshot/verification.json). Archive SHA-256: `060ca4bed584ef193d43e2d18c7057523a9b0432bbef665af03c7717de07f9c7`.

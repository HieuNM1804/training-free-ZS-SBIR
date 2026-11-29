# WaffleCLIP cho SBIR — novelty thấp, cần phát triển thêm

Đã triển khai và chấm full trên Kaggle offline, không gradient hoặc training. Đây là bản thích nghi của [WaffleCLIP, ICCV 2023](https://github.com/ExplainableML/WaffleCLIP), không phải contribution mới. Mục tiêu +4–5 mAP chưa đạt.

| Phương án | Sketchy Ext-1 mAP / P@100 | Sketchy Ext-2 mAP@200 / P@200 | TU-Berlin mAP / P@100 |
|---|---:|---:|---:|
| Semantic Dot | 75,35 / 77,10 | 72,69 / 71,09 | 73,46 / 73,98 |
| 15 mô tả từ ngẫu nhiên | **75,91 / 77,30** | **73,23 / 71,69** | **75,26 / 75,02** |
| 15 từ + 15 chuỗi ký tự | 75,98 / 77,39 | 73,07 / 71,60 | Không chấm |

Cấu hình từ ngẫu nhiên tăng **+0,56 / +0,55 / +1,80 mAP**. Nó được chọn bằng trung bình mAP của hai split Sketchy và khóa tại commit `632a198` trước khi chấm đủ 30 lớp TU. Số truy vấn/ảnh: 14.179/17.100, 12.694/12.552 và 2.130/27.262. Không chọn cấu hình theo TU.

## Cơ chế và điểm khác paper

Mỗi danh từ trong 601 từ công khai được đặt vào 15 mô tả ngẫu nhiên chung cho hai miền. Tạo text embedding riêng dưới prompt drawing/photo, chuẩn hóa từng embedding rồi lấy trung bình không chuẩn hóa lại. Cách này tương đương trung bình cosine trước softmax. Sketch vẫn lấy trung bình xác suất ảnh gốc và ảnh lật; gallery và evaluator giữ nguyên.

Kho từ ngẫu nhiên lấy từ chính 601 danh từ được duyệt, thay vì tài nguyên word_list/GPT của repo gốc. Không dùng tên lớp benchmark để tạo mô tả. Đây là thích nghi có khác biệt tài nguyên, không phải tái lập nguyên cấu hình paper.

## Kiểm chứng và giới hạn

SHA-256 toàn bộ tham số CLIP trùng trước/sau inference trên cả hai GPU; requires_grad=False và grad=None. Đã xác minh 35 điều kiện từ AP/precision từng truy vấn, checksum tensor, ngân hàng text và mã đã gửi.

Bootstrap theo truy vấn cho delta cấu hình từ ngẫu nhiên: Ext-1 [0,47; 0,65], Ext-2 [0,35; 0,76], TU [1,50; 2,11]. Bootstrap macro theo lớp: [-0,12; 1,21], [-0,89; 2,49], [0,52; 3,26]. Cải thiện trung bình chưa đồng nghĩa ổn định trên mọi lớp. Các khoảng theo truy vấn không mô hình hóa phụ thuộc giữa sketch cùng vật thể. TU từng được dùng trong dự án nên không coi là holdout hoàn toàn mới.

Đối chứng pilot cho thấy cả hướng embedding và norm theo khái niệm đều ảnh hưởng điểm. Chỉ giảm nhiệt độ toàn cục không tái tạo được toàn bộ lợi ích. Không diễn giải mức tăng này thành một cơ chế cross-domain mới.

Giữ phương án này làm baseline prior art có thể tái sử dụng. Không tiếp tục tăng số prompt hoặc cộng tricks để gọi là contribution. [Protocol](WAFFLE_SBIR_PROTOCOL.md) · [Khóa](results/waffle-sbir-prior-art/transfer-freeze.json) · [Kiểm chứng](results/waffle-sbir-prior-art/transfer-snapshot/paired-verification.json).

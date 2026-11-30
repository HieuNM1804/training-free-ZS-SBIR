# LAME transductive chưa cải thiện semantic retrieval

Đã triển khai công thức inference của [LAME](https://github.com/fiveai/LAME/blob/master/src/adaptation/lame.py) bằng sparse matrix và thử trên cả tập sketch–photo không nhãn. Chỉ posterior thay đổi; không fit encoder, prototype, mean/covariance, không gradient hoặc training. Đây là prior-art control novelty thấp, chưa phải method mới.

Protocol khác baseline inductive: toàn bộ 14.179/12.694 sketch tham gia suy luận cùng 17.100/12.552 photo, rồi chấm cùng 768 query pilot. Graph lấy từ căn bậc hai semantic posterior đã cố định. Cấu hình và các đối chứng đã ghi trước trong [protocol](LAME_CROSS_DOMAIN_PROTOCOL.md).

| Cấu hình | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Suy luận riêng từng miền | −3,185 | −6,301 |
| Có liên kết xuyên miền | −0,194 | −3,945 |
| Tráo đích liên kết, giữ bậc từng node | −0,048 | −3,165 |
| Chỉ phần nội miền với cùng hệ số như joint | −0,069 | −3,190 |

Thêm liên kết đúng tốt hơn separate tại hệ số đầy đủ, nhưng vẫn kém baseline và kém null tráo liên kết. So với phần nội miền tại hệ số khớp, liên kết thật cũng không giúp. Vì vậy không thể diễn giải hàng joint thành bằng chứng đã khắc phục domain gap.

Chẩn đoán bằng nhãn sau inference: độ thuần cạnh query→photo chỉ 72,87% / 65,11%, thấp hơn cạnh photo→photo 96,53% / 95,12%. Cạnh query→query đạt 86,65% / 82,71%. Cạnh ngẫu nhiên có khoảng 3,97% / 4,86% đúng lớp. Graph thực chứa tín hiệu, nhưng buộc posterior tên từ đồng thuận chưa khai thác được tín hiệu đó để tăng mAP. Phân biệt đúng cùng lớp không đồng nghĩa hai ảnh nên có cùng một phân bố tên từ; đó là một giả thuyết cần đo riêng, chưa phải kết luận đã được chứng minh bởi bảng này.

Một số cấu hình chạm giới hạn 100 vòng; không khẳng định đã tìm optimum toàn cục. Không sweep hệ số hoặc đổi graph sau kết quả. Kết quả không bác bỏ mọi suy luận transductive, mọi geometry hay toàn bộ công trình LAME. Chưa chấm full retrieval/TU cho control này.

Kaggle offline hai T4, khoảng 20,4 / 11,0 giây. Sparse và dense solver khớp dưới 2,99e-7 trên fixture; graph bằng 0 hồi phục unary dưới 2,99e-8; bậc node trước/sau tráo khớp chính xác. Phát lại cả năm điều kiện trên hai split, AP theo công thức rank độc lập khớp dưới 1,79e-7. Nhãn chỉ dùng evaluator và edge-purity diagnosis.

[Nguồn](../research/lame/inference.py) · [Kiểm chứng](results/lame-cross-domain-control/remote-snapshot/verification.json) · [Per-query evidence](results/lame-cross-domain-control/compact-evidence.zip). Archive SHA-256 `da79a17826b4f2671961a945b35ab49258b449a3a30469c152c79e0ed967314e`.

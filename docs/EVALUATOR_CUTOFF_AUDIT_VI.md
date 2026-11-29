# Audit mẫu số AP@200: giữ nguyên evaluator KD

Đã kiểm tra trên phiên Kaggle hiện hành với TorchMetrics **1.9.0**. Không thay evaluator, không chấm lại bằng một quy ước AP khác và không sửa các kết quả trước.

Trong implementation đang cài, `retrieval_average_precision` chọn top-k trước rồi tính trung bình precision tại các vị trí relevant trong chính tập top-k đó. Các relevant nằm ngoài top-k không tham gia mẫu số. Wrapper truyền danh sách top-200 với cùng thứ tự do đó giữ nguyên AP@200/P@200 của implementation này. Đây không phải khẳng định rằng mọi định nghĩa AP@k đều dùng cùng mẫu số.

Kiểm tra thực tế gồm bốn trường hợp tổng hợp: positives ở đầu và đuôi, toàn positives, chỉ positives ngoài top-200, và positives xen kẽ. AP/precision giữa full gallery và top-200 trùng nhau trong cả bốn. Đối chiếu thêm 48 sketch Ext-2 theo seed 42 trên toàn gallery; sai khác lớn nhất bằng **0** cho cả AP và precision. Thử nghiệm không kiểm tra tất cả trường hợp ties hoặc mọi phiên bản TorchMetrics. Phép so dùng cùng thứ tự đã xác định và điểm dựng đơn điệu.

Ví dụ cần ghi rõ khi diễn giải: nếu chỉ mười mục đầu relevant rồi 190 mục không relevant, implementation này cho AP@200=1 nhưng P@200=0,05. Không dùng AP một mình để suy rằng phần lớn top-200 là ảnh đúng. Ví dụ mô tả quy ước hiện hành, không phải đề xuất thay metric.

Toàn bộ tính toán ở Kaggle, inference_mode; local chỉ lưu code và JSON. Mã hàm đang cài được lưu cùng version, checksum, chỉ số 48 query và kết quả từng điều kiện trong [audit.json](results/evaluator-cutoff-audit/audit.json). [Script](results/evaluator-cutoff-audit/audit.py) dùng đúng `kd_eval.py` trong phiên đang chạy. SHA-256 nguồn hàm: `a75465de25b3219465f7c1483c252acbef55cf90b627085a56d509bf58149aa1`.

Kết luận: nghi vấn cắt gallery làm sai mẫu số không xảy ra trong evaluator hiện tại. Không phát hiện cải thiện method hoặc novelty từ kiểm tra này. Mục tiêu contribution mới và +4–5 mAP vẫn chưa đạt.

## Kiểm tra riêng ảnh hưởng của dấu điểm dựng

TorchMetrics có điều kiện loại relevance tại score không dương. Điều này ban đầu làm phát sinh nghi vấn về điểm cosine dựng từ +0,75 đến -0,75. Tuy nhiên `kd_eval._retrieval_metrics` luôn đổi cosine thành `(cosine+1)/2` và chặn dưới bằng epsilon trước khi gọi TorchMetrics. Do đó những cosine dựng âm vẫn tương ứng score dương và giữ relevance.

So sánh lưới cosine có dấu với lưới cosine hoàn toàn dương trên hai trường hợp tổng hợp có positives ở đuôi và 48 query thực tế mỗi split: sai khác AP/precision bằng 0. Các raw posterior dot score trong mẫu đều dương. Đây là phép kiểm tra bổ sung độc lập với kiểm tra top-200; nó bác bỏ nghi vấn lỗi dấu trong wrapper hiện tại, không chứng minh mọi wrapper khác đều đúng.

[Audit dấu](results/evaluator-cutoff-audit/sign-audit.json) và [mã chạy](results/evaluator-cutoff-audit/sign_audit.py) được lưu cùng mã KD thực tế trong phiên. Không đổi quy ước AP, checkpoint, tham số thuật toán hay số liệu baseline sau audit này.

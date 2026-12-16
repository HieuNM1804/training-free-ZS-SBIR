# Khôi phục đúng đầu vào của các thí nghiệm Ext‑1

Sau khi phiên Kaggle cũ kết thúc, các chỉ số lưu trên máy vẫn còn nhưng bộ nhớ tạm của GPU và bảng chẩn đoán ảnh nguồn chưa tải về đã mất. Mục đích của quy trình này là kiểm tra khả năng tái lập của lượt chấm đầu và hoàn thành phép đo phụ.

Các lệnh chạy từ thư mục làm việc riêng của thí nghiệm trên Kaggle, dùng Python, PyTorch, Triton và hai T4. Kho mã có thể đưa vào thư mục này theo đúng cấu trúc. Dữ liệu đầu vào là Sketchy và ViT-B/32 đã gắn với notebook. Chỉ đọc file ảnh thuộc danh sách Ext‑1 trong bản ghi zero. Không cần khôi phục các tập khác.

Trước hết đặt đúng ba bản kê gốc zero.json, mvp-fields.json và mvp-multiplicity.json [từ kho kết quả](results) vào thư mục results ở gốc bản chạy. Từ bản sao mới, chỉ chạy bước sau khi tệp rows.json chưa có.

~~~sh
python -m experiments.ext1_visual_error_audit.stage_ext1
~~~

[stage_ext1.py](../../../experiments/ext1_visual_error_audit/stage_ext1.py) đối chiếu SHA-256 của toàn bộ danh sách đường dẫn của từng miền. Sao chép theo từng tên tệp và giữ nguyên những tệp trùng nội dung. Sau khi lệnh hoàn thành, hai lệnh sau độc lập và có thể chạy đồng thời.

~~~sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.ext1_visual_error_audit.mvp.restore_ext1 sketch
CUDA_VISIBLE_DEVICES=1 python -m experiments.ext1_visual_error_audit.mvp.restore_ext1 photo
~~~

[restore_ext1.py](../../../experiments/ext1_visual_error_audit/mvp/restore_ext1.py) kiểm tra từng tệp với SHA-256 từ phiên cũ. Với mỗi miền cần ba tệp gồm phép đọc gốc kèm attention và lượng cạnh, các value và ma trận đầu ra, kết quả thử thay trọng số ở block 11. Khi có khác biệt về cách tuần tự hóa hoặc tính toán số học của môi trường mới, quá trình này sẽ dừng để kiểm tra. Không cập nhật mã băm tham chiếu theo tệp mới.

Để dựng ba phép chẩn đoán phụ, chạy các module dưới đây với mã commit của bản mã thực sự dùng.

~~~sh
python -m experiments.ext1_visual_error_audit.source_discrimination "$REVISION"
python -m experiments.ext1_visual_error_audit.head_accounting "$REVISION"
python -m experiments.ext1_visual_error_audit.weight_diagnostic "$REVISION"
~~~

Sau khi chép các cặp JSON/NPZ đầu ra từ results về cạnh tài liệu này, dùng lệnh sau tại gốc repo trên CPU.

~~~powershell
python -m experiments.ext1_visual_error_audit.source_report
python -m experiments.ext1_visual_error_audit.head_report
python -m experiments.ext1_visual_error_audit.weight_report
~~~

# P1108 | Có nên giảm trọng số của patch nhận attention từ nhiều query?

**Loại.** Mẫu P1078 với 1.000 / 840 sketch, toàn gallery. Mỗi head ước lượng xác suất query CLS khi đã biết patch được đọc, với xác suất ban đầu đều trên 50 query. Chuẩn hóa lại trên 49 patch và giữ nguyên value, residual, MLP. Không dùng ảnh khác. Đo trên research.ipynb, OpenAI ViT-B/32.

|Điều kiện|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|P376|76,008|76,553|
|DD|75,873|75,744|
|Đảo điều kiện ở sketch|75,903|76,234|
|Chỉ photo|75,831|76,438|
|Cả hai|75,702|76,266|
|Tráo mẫu số ở sketch|76,076|76,594|

Query trừ P376 là −0,105 [−0,377, 0,174] / −0,319 [−0,909, 0,192]. Không vượt tráo mẫu số. Không suy ra mọi patch được nhiều query chú ý đều hữu ích. Bootstrap theo lớp 10.000 lần seed 42. Bốn mốc trong P1095 tái lập với sai số 0. Kiểm tra điểm gần hòa ở rank_audit.csv. Tái lập bằng audit.py với P1095, P1054 và rank_check.py.

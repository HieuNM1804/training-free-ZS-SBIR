# P478 · Giới hạn của ưu tiên từ cố định

Hai sketch có cùng u,v trong 32 từ DD, tên lớp thật ngoài 512. Loại mọi tên lớp trong cặp. Cả hai nửa gallery P302 cùng xác nhận u tốt hơn v ở lớp thứ nhất và ngược lại ở lớp thứ hai. Đặt m = log(qᵤ/qᵥ). Để dịch logit cố định sửa cả hai, phải có m₁ > m₂. Ngưỡng được phép khác nhau cho mỗi cặp từ nên còn rộng hơn hiệu chỉnh theo từng từ.

|Đo trên xung đột|Ext-1|Ext-2|
|---|---:|---:|
|Sketch neo|1.925|2.360|
|Xung đột không thứ tự|457.594|493.011|
|Tỷ lệ m₁ > m₂, %|53,29 [52,15, 54,88]|54,04 [52,69, 55,74]|
|Tốt nhất nếu một ngưỡng mỗi cặp từ, đúng cả hai, %|45,89|46,59|
|DD chưa dịch, đúng cả hai, %|24,33|25,13|
|m₁ > m₂ nếu chênh AP ít nhất 10 điểm trên cả hai nửa, %|55,06|52,54|

Không theo đuổi độ lệch cố định. Không suy ra trần mAP hoặc mất thông tin chung vì đã chọn cặp cùng vào top 32. Mỗi neo một phiếu, CI bootstrap 10.000 lần theo lớp neo với đối tác cố định. Mỗi cột kiểm tra 60 nhóm bằng vét cạn trên mỗi điều kiện. Tái lập P340, mọi vị trí top 32 trùng P301. Dùng P308, `python -B resume.py launch`, `python -B resume.py check`, `python -B report.py`. [Bảng](bounds.csv).

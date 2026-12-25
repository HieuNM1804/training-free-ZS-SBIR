# P154 · Các patch cùng được ưu tiên có gây hại?

**Bác cả hai dự đoán.** Trong 625 cặp cùng nguồn, mức trùng giữa cạnh tranh attention của prefix và ưu tiên trung bình của query patch đi cùng AP cao hơn. Không có căn cứ để trừ logit chung hay tăng trọng số theo chỉ số này. Chưa rõ nó báo độ dễ chung hay lợi ích riêng khi đổi query. Bước tiếp theo dùng bốn ô NP, Qfix, Pfix, FP với cùng 49 patch để kiểm tra hiệu thay query.

|Cách đọc|Tương quan giữa hai hiệu trong cặp [CI95]|Kiểm soát độ tập trung [CI95]|
|---|---|---|
|CLIP|0,340 [0,240, 0,445]|0,347 [0,233, 0,464]|
|FP|0,300 [0,198, 0,395]|0,319 [0,212, 0,418]|
|Psham|0,284 [0,180, 0,382]|0,301 [0,191, 0,400]|

Hai sketch mỗi nguồn, 25 nguồn mỗi lớp, 25 lớp, chỉ Ext‑1. Mỗi sketch đo độc lập trên CPU Kaggle offline, 49 patch, 12 head. AP cho toàn bộ 17.100 ảnh lấy từ P147 và khớp P148 từng sketch. Khoảng 95% bootstrap lớp, 10.000 lượt. Chỉ số đo độ trùng ưu tiên trong một ảnh, chưa đo nền, mức truyền qua value hay tác động nhân quả. [Kế hoạch](plan.md) · [Kết quả](decision.json) · [Khóa](lock.json). Chạy audit.py trong môi trường P151 với sampling.py, chuyển từng dòng JSON vào một mảng observed.json ở P154, chạy check.py tại thư mục có ket-qua.

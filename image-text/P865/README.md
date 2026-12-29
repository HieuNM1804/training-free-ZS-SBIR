# P865 · Cùng điều kiện cho Z, Route và natural49

[Thiết kế](plan.md) · [12 ô](scores.csv) · [Hiệu ứng và CI](effects.csv) · [Kiểm tra](manifest.json). `p865.py` dừng trước khi đo AP do gọi `.numpy()` trên ndarray. `p865b.py` sửa cách lấy bytes và chạy lại toàn bộ trên Kaggle offline. Hai tập phát triển có 14.179 và 12.694 sketch, gallery 17.100 và 12.552 ảnh. Một RGB, một danh sách 32.875 token, dot, sketch luôn dùng drawing. Đánh giá KD-SBIR, bootstrap ghép lớp 10.000 seed 42. N50 dùng CLS gốc, N49 dùng query tự nhiên trên 49 patch, F49 dùng query cố định trên 49 patch. Cả ba giữ residual và MLP.

|Sketch|Photo|Câu photo|β|Ext‑1 @all|Ext‑2 @200|
|---|---|---|---:|---:|---:|
|N50|N50|photo of the|100|75,101|73,286|
|F49|F49|photo of the|100|76,721|73,101|
|N49|F49|photo of the|100|77,170|74,147|
|F49|F49|photo of the|90|76,469|73,458|
|N49|F49|photo of the|90|76,741|74,324|
|F49|F49|drawing of a|90|76,251|74,527|
|N49|F49|drawing of a|90|76,442|75,322|

P376 so Z Route 100 là −0,279 [−1,289, 0,731] và +2,221 [0,489, 3,803]. Đổi β trước, đổi câu photo rồi đổi query sketch cho các bước −0,252, −0,218, +0,191 trên Ext‑1 và +0,356, +1,069, +0,795 trên Ext‑2. Riêng tương tác giữa câu photo và thay query sketch tại β 90 là −0,080 và −0,071, cả hai CI chứa 0. Bảng này tách câu photo với từ điển giữ nguyên. P866 kiểm tra thay từ điển. Không chọn cấu hình riêng theo split.

# Cùng hai phép tô trên FP thuần và P376

[Thiết kế 14a39a22](FP_FILL_AUDIT_PROTOCOL.md) · [Hiệu đính số học 4420bae8](FP_FILL_AUDIT_NUMERIC.md) · [Mã hóa](patchstudy/fp_fill_encode.py) · [Đánh giá 6721411a](patchstudy/fp_fill_audit.py) · Mã hóa [1](patchstudy/fp_fill_encode_1.json), [2](patchstudy/fp_fill_encode_2.json) · Đánh giá [1](patchstudy/fp_fill_audit_1.json), [2](patchstudy/fp_fill_audit_2.json)

**Hai biến thể trong [bảng ban đầu](NEGATIVE_SPACE_RESULTS.md) đều chấm bằng P376.** Đợt này chạy lại cả hai với baseline FP thuần, cosine giữa hai vector FP. Không dùng từ điển khi tính điểm FP. P376 giữ Q của sketch, B của photo và tích vô hướng của hai phân bố trên 32.875 token CLIP. Giữ nguyên mọi photo. Trong cùng một lượt qua CLIP, cùng tensor pixel sketch đi qua cả hai đầu đọc.

| Cách chấm | Sketch | Ext-1 mAP@all | P@100 | Trắng % | Hạng đầu TB | Ext-2 mAP@200 | P@200 | Trắng % | Hạng đầu TB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP | Gốc |69,159|76,85|3,51|38,05|64,692|61,53|2,60|21,01|
| FP | Giữ khoảng rỗng |69,566|77,37|3,17|30,48|67,148|63,78|2,55|20,68|
| FP | Tráo trong patch |69,519|77,58|3,22|31,17|66,750|63,34|2,53|20,82|
| P376 | Gốc |76,442|82,22|7,03|74,09|75,322|73,29|5,29|38,08|
| P376 | Giữ khoảng rỗng |76,815|82,94|6,21|58,46|77,383|75,50|5,13|36,52|
| P376 | Tráo trong patch |76,582|82,85|6,37|60,23|77,588|75,50|4,99|35,91|

Trắng là phần trăm truy vấn không có ảnh đúng trong 200 kết quả. Tráo giữ nguyên đa tập mức xám trong phần pixel trắng được bao quanh ở từng patch. Phép tráo còn dùng phân bố mức xám mà quy tắc chẵn lẻ tạo ra. Chênh với nó chỉ đo hiệu ứng của gán vị trí chính xác trong vùng đã chọn.

## Chênh lệch ghép cặp theo lớp

| Phép trừ trên cùng baseline | Ext-1 và CI 95% | Ext-2 và CI 95% |
|---|---:|---:|
| FP giữ khoảng rỗng trừ gốc |+0,41 [−1,08, 2,14]|+2,46 [−0,23, 5,28]|
| FP tráo trừ gốc |+0,36 [−1,36, 2,32]|+2,06 [−0,98, 5,14]|
| FP giữ khoảng rỗng trừ tráo |+0,05 [−0,62, 0,74]|+0,40 [−0,66, 1,62]|
| P376 giữ khoảng rỗng trừ gốc |+0,37 [−1,37, 2,62]|+2,06 [−0,46, 4,71]|
| P376 tráo trừ gốc |+0,14 [−1,71, 2,59]|+2,27 [−0,53, 5,22]|
| P376 giữ khoảng rỗng trừ tráo |+0,23 [−0,43, 0,97]|−0,21 [−1,45, 0,90]|

Hiệu ứng giữ khoảng rỗng của P376 trừ hiệu ứng đó của FP là −0,03 [−1,05, 0,98] và −0,40 [−1,91, 1,16]. Với tráo là −0,22 [−1,30, 0,89] và +0,21 [−1,64, 2,32]. Hiệu của hai chênh giữ khoảng rỗng trừ tráo giữa hai baseline là +0,19 [−0,22, 0,60] và −0,60 [−1,37, −0,01]. Chưa hiệu chỉnh nhiều phép thử. Không coi hiệu ứng thứ ba trên một split là bằng chứng về lợi thế tổng quát.

**Không có phép tô nào tự tạo thêm 5 điểm trên baseline tương ứng.** P376 vốn đã hơn FP 7,28 / 10,63 điểm. Kết quả không đủ để xem giữ khoảng rỗng là đóng góp chính. Kiểm tra tiếp nếu có cơ chế mới cần so thêm với [đối chứng hai bản đơn giản](FILL_CHOICE_RESULTS.md).

## Kiểm tra số học và tái lập

Do [bất ổn ở pixel sát ngưỡng](FP_FILL_AUDIT_NUMERIC.md), tính lại bình phương khoảng cách nguyên trước khi xác định tập tráo. So với lượt cũ, sai lệch Q của bản tráo vượt 1e−4 tại 212 / 185 sketch, chênh mAP P376 tương ứng +0,000145 / +0,000279. Các con số trong bảng này dùng cách tính đã sửa. Ở cách mới, hai lượt đầy đủ với batch 96 và 64 khớp SHA-256 của bản đồ vùng trên từng split, sai lệch lớn nhất giữa đặc trưng dưới 2,39e−7. Lỗi gộp sai số cặp đơn tại 30e14f0c dừng trước khi chấm, đã giữ trục photo độ dài 1 tại 6721411a.

Kiểm tra 8 cặp mỗi split trên cả 6 cấu hình, đọc lại từ pixel, thêm photo điểm cao hơn trong mọi trường hợp, bớt, lặp, đảo và thay sketch cùng lô. Sai lệch tối đa 1,53e−6 / 1,70e−6, dưới ngưỡng 2e−4. Chạy [KD-SBIR](ab_src/tf_sbir/metrics.py) trên [thứ hạng mã hóa đơn điệu](patchstudy/ranking_depth.py) của mọi cấu hình, cùng mọi ảnh kể cả trùng, chênh với tính theo hạng dưới 0,000020 điểm phần trăm mỗi truy vấn. 14.179 sketch và 17.100 photo Ext-1, 12.694 sketch và 12.552 photo Ext-2. Seed 42, 10.000 lượt bootstrap ghép lớp, hai tập phát triển, không dùng TU-Berlin.

Trên A100 qua training-free.ipynb, dùng các đầu vào [lượt chẵn lẻ](NEGATIVE_SPACE_RESULTS.md). Đặt PYTHONPATH tới ab_src, chạy `python -Bu ../patchstudy/fp_fill_encode.py > fp_fill_encode.log` rồi `python -Bu ../patchstudy/fp_fill_audit.py > fp_fill_audit.log`. Dùng 10 worker mã hóa và 6 tiến trình CPU đọc thứ hạng để chạy evaluator.

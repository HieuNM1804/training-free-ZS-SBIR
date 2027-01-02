# Tên hữu ích thường có trong 32 từ của photo nhưng vắng ở 32 từ sketch

[Giao thức 4e005174](INVERSION_TERMS_PROTOCOL.md) · [Bộ đếm CUDA](patchstudy/inversion_terms.py) · [Đánh giá 43083d14](patchstudy/inversion_audit.py) · [Ext-1](patchstudy/inversion_audit_1.json) · [Ext-2](patchstudy/inversion_audit_2.json)

**Ưu tiên cách đọc bằng chứng yếu phía sketch cho các từ photo đề xuất.** Trong 13,26 / 6,90 điểm mAP [mất ở 111](ERROR_TRIAD_RESULTS.md), tên lớp đúng có xác suất thấp hơn hoặc bằng trên photo đúng chỉ chiếm 0,49 / 0,19. Có 8,09 / 5,08 điểm thuộc các cặp mà giữ riêng hai tên đã ưu tiên ảnh đúng. Trong số đó 5,12 [3,77, 6,67] / 3,88 [2,60, 5,27] nằm ở tình huống tên đúng trong 32 từ đầu photo đúng nhưng sau 32 từ đầu sketch. Đây là phân bổ lỗi, chưa biết có chọn ra được tên đó hoặc có hại ở các cặp khác hay không.

## Ba khả năng trong 111

Với mỗi ảnh đúng a bị ảnh sai b vượt, hỏi riêng sketch, a và b giữa tên cần tìm y và tên đối thủ c sau khi khóa thứ hạng. Nhóm 111 nghĩa là cả ba chọn đúng giữa hai tên. Không yêu cầu chúng đứng đầu khi so với 32.875 từ. Một lỗi được gán vào đúng một cột A, B, C.

- A khi p_a[y] ≤ p_b[y]. Xác suất tên đích không ưu tiên a. Hai tên cùng nhau cũng không thể ưu tiên a trong nhóm này.
- B khi p_a[y] > p_b[y], nhưng cộng cả hai hạng tử q[y] p[y] và q[c] p[c] thì a không thắng b.
- C khi hai hạng tử cùng nhau ủng hộ a. Toàn bộ các từ khác làm đảo điểm hoặc dẫn tới hòa trong điểm từng cặp.

| Dữ liệu | Tổng 111 | A | B | C | C − A − B [95%] |
|---|---:|---:|---:|---:|---|
|Ext-1 P376 @all|13,26|0,49|4,68|8,09|+2,93 [1,44, 4,54]|
|Ext-1 P376 @200|4,52|0,02|1,18|3,32|+2,13 [1,38, 3,00]|
|Ext-1 Hai bản @all|12,86|0,49|4,40|7,97|+3,07 [1,58, 4,66]|
|Ext-1 Hai bản @200|4,17|0,01|1,04|3,12|+2,07 [1,30, 2,91]|
|Ext-2 P376 @all|14,17|1,14|4,94|8,09|+2,01 [−2,04, 5,26]|
|Ext-2 P376 @200|6,90|0,19|1,63|5,08|+3,26 [1,49, 5,01]|
|Ext-2 Hai bản @all|13,43|1,26|4,61|7,56|+1,69 [−2,12, 4,75]|
|Ext-2 Hai bản @200|6,03|0,19|1,35|4,49|+2,94 [1,54, 4,45]|

## Có thể biết tên nào cần xét không?

Phân tách riêng phần C. Bốn cột đầu chia theo vị trí tên y trong 32 từ đầu. Cột cuối là phần C mà cosine FP xếp đúng trên chính cặp này, có thể trùng các cột khác. FP xếp đúng chưa chắc đưa được ảnh vào top 200. Không dùng hạng của photo khác để chấm.

| Dữ liệu | Chỉ sketch | Chỉ photo đúng | Cả hai | Không bên nào | FP xếp đúng |
|---|---:|---:|---:|---:|---:|
|Ext-1 P376 @all|1,35|5,12|1,02|0,60|3,92|
|Ext-1 Hai bản @all|1,51|4,80|1,07|0,59|3,98|
|Ext-2 P376 @200|0,01|3,88|0,81|0,38|2,23|
|Ext-2 Hai bản @200|0,01|3,33|0,89|0,26|1,88|

Đối chiếu [đề cử từ độc lập](PAIRED_NAMES_RESULTS.md). Đòi tên thuộc cả hai danh sách bỏ sót phần lớn C. Từ xuất hiện ở một phía chưa có nghĩa là có thể biết từ nào trong 32 từ đó là tên đích. Một bộ đề cử từ photo phải chịu cả rủi ro nâng điểm cho từ sai và tên vắng ở sketch thật sự. [P301](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/research/image-text/image-text/P301/README.md) từng đo trần chọn từ của sketch bằng nhãn.

## Nhóm đối chiếu

Cột đầu xét trường hợp A của nhóm 111 rồi dùng logit y trừ trung bình logit riêng photo để so. Cột tiếp theo vẫn xét A nhưng dùng phân bố từ đọc từ FP photo. Cột thứ ba xét toàn bộ 111 và đo FP cosine ưu tiên a. Ba cột 011 áp dụng cùng phân hoạch khi chỉ sketch trả lời sai. Hai phần A và B trong 011 có tổng lớn hơn C ở cả hai split. Mọi ô là số điểm mất có điều kiện trên xếp hạng gốc, đơn vị mAP toàn tập. Không cộng cột chồng lấn.

| Hàng | A đổi sau trừ tâm | A đổi với FP qua từ | 111 đúng theo FP | A 011 | B 011 | C 011 | Thiếu tên | Photo sai | Trắng |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Ext-1 P376 @all|0,05|0,29|6,59|0,01|4,89|1,69|2,74|0,97|0,00|
|Ext-1 Hai bản @all|0,05|0,29|6,50|0,01|4,33|1,56|2,42|0,96|0,00|
|Ext-2 P376 @200|0,03|0,09|3,25|0,11|4,65|1,55|4,69|1,49|5,29|
|Ext-2 Hai bản @200|0,04|0,08|2,67|0,07|3,67|1,41|4,49|1,36|4,88|

## Tái lập

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Hai bản|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|

Chạy inversion_audit.py từ thư mục đầu ra của error_triad.py trong training-free.ipynb trên A100 40 GB. Khóa đủ ba bảng xếp hạng trước khi đọc tên. Liệt kê từng cặp đảo, kiểm tổng số ảnh sai trước từng ảnh đúng, trọng số 100/(r H) và tổng mất theo từng sketch dưới 1,85 × 10⁻¹³ sai số tuyệt đối. Sai số so PyTorch liệt kê riêng trên mẫu dưới 4 × 10⁻¹⁴. Khớp nhóm với lần trước dưới 4 × 10⁻¹⁵, không hòa tên tại hạng 32. Chấm lại KD-SBIR với 3 worker, lệch từng truy vấn dưới 0,000020 điểm. Bootstrap ghép lớp 10.000 lượt seed 42, phá hòa cùng seed, giữ ảnh trùng. Không thay điểm suy luận, không sử dụng TU-Berlin hay thêm dữ liệu. Hai split này là tập phát triển.

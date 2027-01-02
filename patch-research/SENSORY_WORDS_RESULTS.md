# Chưa chứng minh được tác dụng riêng của thông tin xúc giác

[Giao thức 227e2247](SENSORY_WORDS_PROTOCOL.md) · [Ánh xạ](patchstudy/sensory_bank.py) · [Điểm 0a93063d](patchstudy/sensory_grade.py) · [Ext-1](patchstudy/sensory_grade_1.json) · [Ext-2](patchstudy/sensory_grade_2.json)

**Dừng ưu tiên từ theo tích nhìn và chạm.** Cùng mức phân tán trọng số, chỉ sắp theo nhìn đạt 77,56 / 75,82 so với 77,31 / 75,49 của phương pháp. Hiệu ứng sau khi tráo chạm chưa đủ rõ để tách khỏi biến thiên theo lớp. Không chỉnh tiếp hàm trọng số trên hai split.

| Hàng | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 gốc và tô|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Nhìn × chạm|77,312 / 82,421 / 7,321 / 75,403|75,485 / 73,722 / 5,286 / 39,575|
|Nhìn|76,879 / 82,454 / 7,039 / 74,858|75,567 / 73,592 / 5,278 / 38,897|
|Chạm|77,033 / 82,290 / 7,208 / 74,854|75,362 / 73,539 / 5,231 / 39,216|
|Nhìn bình phương|77,177 / 82,585 / 7,243 / 75,663|75,719 / 73,795 / 5,412 / 39,471|
|Nhìn × nghe|75,970 / 81,485 / 7,377 / 75,074|75,763 / 73,698 / 5,404 / 40,872|
|Nhìn × chạm bị tráo|77,013 / 82,441 / 7,321 / 76,208|75,097 / 73,299 / 5,601 / 41,148|
|Giữ trọng số, xếp theo nhìn|77,564 / 82,701 / 7,405 / 76,985|75,817 / 74,029 / 5,349 / 40,174|
|Chỉ đổi tử|76,296 / 82,347 / 7,335 / 82,710|75,229 / 73,182 / 5,262 / 39,639|
|Chỉ đổi mẫu|76,914 / 81,538 / 7,166 / 67,646|75,113 / 73,453 / 5,207 / 38,121|
|Chỉ 1.363 tên chung THINGS|78,017 / 79,987 / 7,821 / 79,697|71,240 / 69,931 / 6,231 / 49,490|

| Nhìn × chạm trừ mốc | Δ mAP Ext-1 [95%] | Δ mAP Ext-2 [95%] |
|---|---|---|
|FP|+8,15 [5,84, 10,56]|+10,79 [6,88, 14,86]|
|P376|+0,87 [0,49, 1,28]|+0,16 [−0,39, 0,74]|
|P376 gốc và tô|−0,55 [−1,88, 0,61]|−2,61 [−4,21, −1,02]|
|Nhìn|+0,43 [0,09, 0,80]|−0,08 [−0,49, 0,34]|
|Nhìn × chạm bị tráo|+0,30 [−0,51, 1,16]|+0,39 [−0,72, 2,04]|
|Giữ trọng số, xếp theo nhìn|−0,25 [−0,83, 0,34]|−0,33 [−0,68, −0,01]|

### Dự đoán kiểm chứng sau xếp hạng

Giữ bộ quyết định tên [111](ERROR_TRIAD_RESULTS.md) của P376 gốc. Mất mAP trong nhóm này giảm 1,03 [0,66, 1,44] / 0,27 [−0,05, 0,64] điểm. Nhóm chỉ sketch sai tăng mức mất 0,23 [0,10, 0,39] / 0,04 [−0,16, 0,27]. Tổng sai khác giữa các thành phần và 100 − AP dưới 3,5 × 10⁻¹³. Không có bằng chứng nhất quán cho cơ chế ngữ nghĩa.

Trên [nhóm FP mạnh, P376 không tìm ra ảnh đúng trong 200 ảnh đầu](DIRECT_GAP_RESULTS.md), chỉ 5/217 và 0/161 truy vấn vượt phân vị 95% số ảnh trúng ngẫu nhiên theo kích thước từng lớp. Trong nhóm ngược lại giữ được 46/51 và 85/91. Đây là phân tích theo nhóm chọn sau đánh giá.

### Dữ liệu và tái lập

Dùng ba cột trung bình của [Lancaster Sensorimotor Norms, Lynott và cộng sự](https://doi.org/10.3758/s13428-019-01316-z) từ [kho OSF](https://osf.io/rwhs6/) theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Tải 48wsc trong bộ nhớ, xác minh SHA-256, lấy nhìn, chạm, nghe cho 12.110 trong 32.875 chuỗi. Khối lượng từ khớp trung bình của sketch là 39,74% / 39,06%, photo 43,79% / 40,52%. Các từ khác giữ trọng số 1. Tráo làm đổi 11.979 giá trị trong 69 nhóm. Không nhận tài nguyên này là đóng góp. Chưa đánh giá phổ quát trên vật thể ít được chạm.

Dùng tokenizer OpenAI CLIP, ghi kết quả hàm source() của sensory_bank.py vào sensory.bin bên cạnh sensory_grade.py, chạy từ cùng thư mục đầu ra sau ce_language.py, open_encode.py và [THINGS](CORE_COMPETITION_RESULTS.md). Không lưu bảng vào Git. Trên training-free.ipynb, A100 40 GB, 4 worker kiểm SHA, 9 worker phát lại 13 hàng KD-SBIR, sai lệch lớn nhất từng truy vấn dưới 0,000023 điểm. Dựng từ pixel 12 cặp mỗi split, thêm ứng viên điểm cao hơn cho cả 24 cặp, thay đổi sketch khác, bỏ, đảo và lặp ảnh. Sai lệch tuyệt đối dưới 6,94 × 10⁻⁷. Dùng gallery đầy đủ có bản trùng, bootstrap ghép theo lớp 10.000 lần seed 42. Chưa chỉnh nhiều phép, hai split đều dùng phát triển, không mở TU-Berlin.

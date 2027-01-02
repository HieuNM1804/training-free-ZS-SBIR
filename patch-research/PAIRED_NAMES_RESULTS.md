# Hỏi hai tên do cặp ảnh đề cử không tái hiện ưu thế khi biết cặp tên đúng

[Đặt trước 5299a9d4](PAIRED_NAMES_PROTOCOL.md) · [CUDA 8a90c6d5](patchstudy/paired_names.py) · [Chấm a3f49898](patchstudy/paired_grade.py) · [Ext-1](patchstudy/paired_grade_1.json) · [Ext-2](patchstudy/paired_grade_2.json)

**Dừng score này.** Mỗi ảnh đề cử một từ theo phân bố trên 32 từ đầu của riêng ảnh đó. Tính xác suất hai ảnh chọn giống nhau khi được hỏi cùng hai từ. So với P376 +0,39 [−0,47, 1,31] / −2,24 [−3,81, −0,76]. So với đối chứng hai bản −1,03 [−2,47, 0,37] / −5,01 [−7,04, −2,97]. So FP +7,67 [5,11, 10,30] / +8,39 [4,48, 12,45]. Không đạt yêu cầu về đóng góp mới.

| Phương pháp | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376 hai bản|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Xác suất đồng ý|76,834 / 80,330 / 6,474 / 64,753|73,085 / 71,953 / 4,963 / 35,080|
|D, chỉ trùng ID đề cử|70,872 / 78,163 / 6,164 / 44,613|71,211 / 69,444 / 4,963 / 33,462|
|C, chỉ tích hai biên|76,822 / 80,335 / 6,446 / 64,729|72,969 / 71,886 / 4,924 / 35,010|
|Chỉ giữ dấu biên|70,549 / 77,698 / 5,868 / 44,250|70,585 / 68,878 / 4,892 / 32,862|
|Đề cử đều|72,472 / 76,655 / 6,820 / 77,161|69,121 / 67,301 / 5,656 / 41,016|
|Đảo thứ tự trả lời của photo|75,985 / 79,885 / 7,426 / 73,725|71,962 / 70,938 / 5,184 / 39,010|

D là xác suất đề cử cùng từ. C là trung bình tích hai biên có dấu trong [công thức](PAIRED_NAMES_PROTOCOL.md). Trên toàn bộ cặp ảnh, D=0 ở 91,7% / 88,9%. C đã cho điểm gần bằng công thức đầy đủ. Tỷ lệ truy vấn trắng tính trong 200 ảnh đầu. Chỉ 0/217 và 4/161 truy vấn FP mạnh nhưng P376 trắng vượt mốc mạnh trở lại. Chiều ngược còn 35/51 và 61/91.

## Mức mất theo [ba quyết định](ERROR_TRIAD_RESULTS.md)

Chênh mức mất so P376 ở 111, tức sketch và cả hai photo đều phân biệt đúng hai tên thật khi được hỏi sau chấm, là −0,52 [−1,34, 0,28] / +1,76 [0,88, 2,62] điểm. Với 011, khi chỉ sketch chọn sai, chênh −0,02 [−0,13, 0,08] / −0,38 [−1,05, 0,35]. Dấu dương biểu thị tăng mức mất. Tổng khớp từng AP với sai số dưới 4 × 10⁻¹³. Khả năng so đúng hai tên được chỉ định trực tiếp chưa chuyển thành cải thiện khi hai bên tự đặt câu hỏi. Không có phép nào trong truy hồi dùng tên thật, lớp đối thủ hoặc ảnh khác.

## Kiểm tra

Tính hết 1.024 cặp từ mỗi cặp ảnh bằng CuPy và CUDA. Sai số tuyệt đối so liệt kê xác suất trực tiếp trên dữ liệu mẫu, so chính mình và phân bố đều dưới 6 × 10⁻¹⁶. Thử từ pixel 12 cặp mỗi split với lô có thêm photo mạnh, bớt, đảo và lặp ở cả hai phía, sai số dưới 1,35 × 10⁻⁶. Cả 9 cấu hình qua KD-SBIR, lệch mỗi truy vấn dưới 0,000021 điểm. A100 40 GB, 9 worker. Giữ mọi ảnh trùng. Hoán vị và 10.000 bootstrap ghép lớp seed 42, chưa hiệu chỉnh nhiều phép. Chạy paired_grade.py qua training-free.ipynb sau ce_language.py và open_encode.py. CuPy báo cảnh báo deprecation cho ExternalStream, script hoàn tất. Không dùng TU-Berlin.

Phép đồng ý dựa trên lựa chọn hai phương án đã có nền tảng [Bradley–Terry](https://mlhp.stanford.edu/src/chap1.html) và liên quan [Weighted Kendall](https://arxiv.org/abs/1802.08526). Không nhận phép so cặp đơn thuần là mới.

# Còn dư địa khi chỉ nâng một từ ngoài 32 của sketch, khó ở bước từ chối đề xuất sai

[Thiết kế và hiệu đính trước chấm ec8a9a44](PROPOSAL_BOUNDS_PROTOCOL.md) · [Khoảng điểm](patchstudy/proposal_bounds.py) · [Đánh giá 596a08ad](patchstudy/proposal_grade.py) · [Ext-1](patchstudy/proposal_grade_1.json) · [Ext-2](patchstudy/proposal_grade_2.json)

**Không dùng phép nâng vô điều kiện.** Khi chọn mức tăng lớn nhất cho mỗi photo mà không biết nhãn, mAP giảm từ 76,44 / 75,32 xuống 53,23 / 63,35. Biết đúng tên cần tìm để chọn đề xuất cho kết quả hậu kiểm 81,20 / 82,63. Đây là khoảng cách giữa một đối chứng thực và một phép dùng đáp án. Chưa có phương pháp xác định tên đúng từ sketch.

### Quy tắc dùng được khi không biết nhãn

Giữ các tích gốc. Xét 32 tên đứng đầu của photo nằm ngoài 32 tên đầu của sketch. Với mỗi từ trong tập hiệu, tính mức tăng nếu thay trọng số bên sketch bằng xác suất của từ đứng hạng 32. Cộng đúng một mức lớn nhất, hoặc tất cả nếu ghi rõ. Hạng 1 là đối chứng bỏ yêu cầu không vượt nhóm đầu. Mỗi photo tính riêng. Nếu tập rỗng thì giữ gốc. Không chuẩn hóa lại. Hai bản dùng trung bình hai phân bố sketch trước khi lấy 32 tên.

| Chấm trực tiếp | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|P376, nâng một tới hạng 32|53,227 / 70,650 / 6,171 / 56,378|63,346 / 55,296 / 7,019 / 40,866|
|P376, nâng một tới hạng 1|5,041 / 3,376 / 37,365 / 441,531|5,750 / 3,959 / 48,354 / 312,872|
|P376, nâng mọi đề xuất tới hạng 32|50,256 / 70,567 / 10,085 / 93,487|63,564 / 53,329 / 8,382 / 60,518|
|Hai bản|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Hai bản, nâng một tới hạng 32|52,934 / 71,409 / 5,431 / 47,419|66,076 / 57,703 / 6,105 / 36,327|
|Hai bản, nâng một tới hạng 1|5,066 / 3,402 / 37,816 / 449,855|5,684 / 3,922 / 49,283 / 315,897|
|Hai bản, nâng mọi đề xuất tới hạng 32|49,705 / 71,245 / 9,401 / 80,376|66,109 / 55,458 / 8,051 / 56,185|

### Chỉ dùng đánh giá

Mỗi ô ghi mAP khi **biết tên / biết photo đúng / cận trên**. Biết tên cho phép nâng đúng tên lớp sketch nếu nó thuộc tập đề xuất, cùng thao tác với ảnh đúng và ảnh sai. Không có ID thì giữ nguyên. Biết photo đúng nâng cực đại trên mọi ảnh đúng và giữ nguyên mọi ảnh sai. Cận là mức tốt nhất có thể trên Ext-1 khi ra quyết định riêng từng cặp bằng đáp án. Ở Ext-2 là cận trên, chưa chắc đạt được.

| Miền thay đổi | Ext-1 | Ext-2 |
|---|---|---|
|P376, nâng một tới hạng 32|81,200 / 87,009 / 87,009|82,634 / 87,574 / 89,712|
|P376, nâng một tới hạng 1|87,927 / 97,744 / 97,744|91,283 / 98,283 / 99,554|
|P376, nâng mọi đề xuất tới hạng 32|— / 94,340 / 94,340|— / 91,426 / 92,415|
|Hai bản, nâng một tới hạng 32|82,278 / 87,957 / 87,957|84,239 / 88,360 / 90,323|
|Hai bản, nâng một tới hạng 1|88,401 / 98,075 / 98,075|91,710 / 98,288 / 99,478|
|Hai bản, nâng mọi đề xuất tới hạng 32|— / 94,984 / 94,984|— / 91,856 / 92,813|

Chênh so P376 khi **biết tên**, không vượt xác suất hạng 32, là +4,76 [3,04, 6,82] / +7,31 [4,04, 10,97]. Cùng phép trên hai bản tăng +4,42 [2,86, 6,25] / +6,14 [3,32, 9,32] so hai bản. Cận trên của mức tăng khi cho phép quyết định theo từng cặp so P376 gốc là +10,57 [8,36, 12,96] / +14,39 [9,23, 20,36]. Các kết quả hậu kiểm đều không hợp lệ cho truy hồi thực tế. Việc giữ các tích cũ cũng không bảo toàn toàn bộ thứ hạng nếu tăng sai.

### Kiểm tra

Chạy proposal_grade.py sau open_encode.py trên training-free.ipynb, A100 40 GB. Dựng trước toàn bộ khoảng và điểm từng cặp, sau đó mới dùng tên lớp và nhãn trong đánh giá. Mốc 200 dùng số ảnh đúng thực tế, nên cận xét tất cả số hit từ bi quan đến lạc quan. Trước khi chạy đã sửa cận để cho phép tăng ảnh sai làm giảm số hit. Kiểm tra 145.152 trường hợp trên 32 bộ khoảng bốn phần tử, 14 mẫu gán nhãn, 81 bộ mức điểm và bốn độ sâu. Có ví dụ độ sâu giới hạn mà cận vượt tối đa trong lưới 16,67 điểm. Không suy rộng sai số đó sang dữ liệu thật.

Thử 12 cặp từ pixel mỗi split, đủ 8 điểm gốc và biến thể, thêm ảnh có điểm cao hơn cho mọi cặp, đổi sketch cùng lô, lặp, xóa và đảo ảnh. Sai số tuyệt đối dưới 1,14 × 10⁻⁶ trên mẫu. Liệt kê từ trực tiếp so với tính véc-tơ trên 2 × 11 × 15 cặp mỗi split lệch dưới 1,4 × 10⁻¹⁷. Chấm lại 9 hàng không nhãn với 9 worker KD-SBIR, sai lệch AP hoặc precision từng truy vấn dưới 0,000020 điểm. Hàng hậu kiểm dùng công thức theo hạng. Seed 42 cố định phá hòa, bootstrap ghép lớp 10.000 lần, giữ ảnh trùng. Không hiệu chỉnh nhiều so sánh. Hai tập phát triển, không dùng TU-Berlin.

# Dừng chọn một từ bằng ô mực làm thay đổi logit mạnh nhất

[Đặt trước 4f4f4618](STROKE_WITNESS_PROTOCOL.md) · [Xóa nét 2e416d2a](patchstudy/stroke_erase.py) · [Ghép từ](patchstudy/stroke_pair.py) · [Chấm 47732772](patchstudy/stroke_grade.py) · Mã hóa [1](patchstudy/stroke_erase_1.json), [2](patchstudy/stroke_erase_2.json) · Kết quả [1](patchstudy/stroke_grade_1.json), [2](patchstudy/stroke_grade_2.json)

Xóa riêng từng ô có nét rồi chọn từ có logit giảm nhiều nhất so với hình nguyên. Hiệu quả nhỏ trên Ext-1 và chưa lặp lại ở Ext-2. **Ngay cả khi biết đáp án, một lần chọn giữa hai từ đã ghép chỉ hơn chọn ngẫu nhiên 0,063 [0,048, 0,081] / 0,182 [0,132, 0,237] điểm mAP.** Cận này áp dụng cho một cặp và một mức tăng cụ thể. Không loại khả năng khai thác nhiều từ cùng lúc.

## Chọn một trong hai từ có cùng cơ hội

Mỗi sketch ghép một cặp từ ngoài top 16 theo [thiết kế](STROKE_WITNESS_PROTOCOL.md). Tỷ số trung vị các xác suất ban đầu là 1,21 / 1,21, các mức tăng sau tô 1,17 / 1,18, các hạng gốc 1,24 / 1,25. Lấy danh sách của hai bản, bỏ phần tăng của cả hai từ, rồi cho một từ nhận giá trị nhỏ hơn trong hai mức tăng cũ. Lượng xác suất di chuyển trung bình 0,00190 / 0,00205. Có 14.113/14.179 và 12.685/12.694 sketch ghép được, số cặp cho AP khác nhau là 14.044 / 5.578. Không đổi điểm đối với sketch không ghép được.

Độ chính xác ưu tiên từ cho AP cao hơn, gán trọng số theo trị tuyệt đối chênh AP. Cặp bằng AP không đóng góp trọng số. Phiếu hòa được nửa điểm. Chênh mAP so tung đồng xu tính trên toàn tập. Khoảng 95% ghép lớp 10.000 lần, seed 42, chưa hiệu chỉnh nhiều phép.

| Quy tắc chọn | Đúng có trọng số 1 (%) | 2 (%) | Δ mAP 1 | Δ mAP 2 |
|---|---|---|---|---|
|Giảm logit lớn nhất|66,72 [60,08, 72,75]|51,00 [43,58, 58,15]|+0,021 [0,010, 0,033]|+0,004 [−0,025, 0,028]|
|Xác suất gốc|49,81 [43,11, 58,50]|47,88 [41,04, 54,48]|−0,000 [−0,009, 0,010]|−0,008 [−0,030, 0,017]|
|Lượng tăng|54,65 [47,59, 60,78]|51,57 [44,46, 56,88]|+0,006 [−0,003, 0,015]|+0,006 [−0,017, 0,028]|
|Xác suất sau tô|56,25 [48,71, 63,26]|54,27 [47,25, 60,30]|+0,008 [−0,001, 0,019]|+0,015 [−0,009, 0,041]|
|FP sketch với từ|69,18 [60,88, 75,90]|48,55 [42,76, 56,20]|+0,024 [0,011, 0,039]|−0,005 [−0,030, 0,020]|
|Giảm trung bình|56,03 [47,19, 64,88]|52,66 [45,85, 59,07]|+0,008 [−0,003, 0,020]|+0,010 [−0,014, 0,033]|
|Độ lệch chuẩn|68,58 [60,77, 74,95]|56,48 [46,50, 66,13]|+0,023 [0,011, 0,038]|+0,024 [−0,013, 0,061]|
|Tăng lớn nhất khi xóa|58,13 [50,47, 65,01]|49,73 [42,50, 57,73]|+0,010 [0,001, 0,020]|−0,001 [−0,028, 0,027]|
|Xoay từ ngẫu nhiên|47,99 [40,99, 54,19]|44,43 [39,86, 49,45]|−0,003 [−0,011, 0,006]|−0,020 [−0,039, −0,002]|
|Giảm cực đại trừ trung bình|67,29 [60,06, 73,25]|53,93 [44,23, 62,98]|+0,022 [0,010, 0,035]|+0,014 [−0,022, 0,049]|

So chọn q cao hơn, quy tắc cực đại tăng +0,021 [0,006, 0,039] / +0,011 [−0,021, 0,043]. Trên tập chặt với cả ba tỷ số ≤1,2, có 2.907 / 2.615 cặp, độ chính xác có trọng số là 71,13% / 51,58%. Bỏ cặp chứa ID đơn của tên lớp sau chấm, còn 55,82% / 46,70%. Riêng 143 cặp chứa tên lớp trên Ext-1 đóng góp 0,016 trong 0,021 điểm. Không biết tên lớp khi quyết định. Trên Ext-2 hơn nửa cặp không thay AP@200, làm giới hạn khả năng diễn giải theo độ chính xác.

## Truy hồi

| Điểm | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP cosine|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Hai bản đầy đủ|77,861 / 84,110 / 5,924 / 59,318|78,098 / 76,071 / 4,884 / 34,870|
|Chọn ID nhỏ|77,841 / 84,096 / 5,931 / 59,411|78,098 / 76,056 / 4,853 / 34,629|
|Chọn ID lớn|77,832 / 84,052 / 5,945 / 59,364|78,070 / 76,039 / 4,861 / 34,658|
|Chọn theo xóa nét|77,857 / 84,107 / 5,924 / 59,399|78,088 / 76,050 / 4,861 / 34,703|

Trắng là tỷ lệ truy vấn có 0 ảnh đúng trong 200 kết quả. So với hai bản đầy đủ, bộ chọn chênh −0,003 [−0,021, 0,012] / −0,011 [−0,048, 0,025]. Độ lệch chuẩn có tín hiệu trên Ext-1 nhưng chưa đủ trên Ext-2. Nếu kiểm chứng ở toàn bộ từ cần phân biệt vai trò của bất kỳ vùng cụ thể với biến động chung do xóa một phần hình.

## Phạm vi và tái lập

[Bhunia và cộng sự](https://arxiv.org/abs/2203.14817) đã học bộ chọn tập con nét để bỏ nhiễu. [Bandyopadhyay và cộng sự](https://arxiv.org/abs/2403.09480) đã dùng bản đồ đóng góp theo nét và từng phần nét cho các tác vụ có truy hồi. Thí nghiệm này kiểm tra nhận biết đúng từ thông qua xóa một ô vật lý trước 12 block. Một ô có thể cắt qua nhiều nét. Nó không đại diện cho một lần đặt bút. Không quy đóng góp mới cho occlusion.

Chạy stroke_erase.py rồi stroke_grade.py sau [open_encode.py](patchstudy/open_encode.py), với ab_src trên PYTHONPATH. A100 40 GB qua training-free.ipynb, 10 luồng đọc sketch, 6 worker KD. Tổng 235.472 / 206.995 lần xóa ở sketch, giữ mọi ảnh trùng. Trên 11 can thiệp rải trong batch đầu mỗi split, kiểm tra đầu vào xóa pixel so thay conv1 lệch dưới 7,27 × 10⁻⁷. Đổi batch và đọc một hình lệch dưới 9,50 × 10⁻⁷. Phát lại toàn bộ Q lệch dưới 1,52 × 10⁻⁶. Chọn lại cặp và dựng chỉ mục từ vector khi thêm, bớt, đảo, nhân đôi mỗi phía cho sai số điểm dưới 1,21 × 10⁻¹⁵. Đối chiếu KD trên sáu hàng sai số từng sketch dưới 0,000020 điểm. Khi cần một bảng xếp hạng duy nhất, hòa chọn ID nhỏ. Không dùng TU-Berlin.

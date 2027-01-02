# Khôi phục xác suất gần hơn vẫn không cải thiện thứ hạng so với chia đều

[Thiết kế e1cd6851](HIDDEN_WORDS_PROTOCOL.md) · [Phục hồi 6b8395d8](patchstudy/hidden_words.py) · [Chấm](patchstudy/hidden_grade.py) · [Ext-1](patchstudy/hidden_grade_1.json) · [Ext-2](patchstudy/hidden_grade_2.json)

**Dừng khôi phục bằng nghiệm chuẩn nhỏ nhất.** Với bốn bản, so với chia đều phần sau 16 từ, ΔmAP −0,03 [−0,44, 0,42] / −0,20 [−0,65, 0,29] điểm. Với sketch gốc là −0,24 [−0,60, 0,13] / −0,28 [−0,71, 0,20]. Điểm với bốn bản cao hơn FP +8,07 [5,26, 11,05] / +14,36 [9,70, 19,09]. So với chính bốn bản chấm đủ thay đổi −1,39 [−2,04, −0,83] / +0,15 [−0,38, 0,74]. Tăng so với FP không chứng minh giá trị của phép suy ra từ thiếu.

## Đối chứng

Giữ nguyên mã photo gồm 16 ID 16 bit và 16 xác suất fp16 trong các dòng giới hạn từ. Với các từ bị lược, mặc định lấy tổng còn lại chia đều cho số từ. Trên 16 từ đầu của sketch không thuộc 16 tên photo, sửa về ước lượng nếu có. Đọc chéo thật dùng giá trị của photo trước khi cắt, không cần nhãn nhưng có thêm thông tin. Gốc và bốn bản dùng đúng [cùng cấu hình](NAME_REMOVAL_RESULTS.md). Bốn bản là gốc, tô và hai bản lật ngang.

| Cách tính | Ext-1 mAP@all / P@100 / trắng % / hạng đầu TB | Ext-2 mAP@200 / P@200 / trắng % / hạng đầu TB |
|---|---|---|
|FP|69,159 / 76,854 / 3,512 / 38,053|64,692 / 61,532 / 2,600 / 21,009|
|P376|76,442 / 82,218 / 7,032 / 74,090|75,322 / 73,286 / 5,286 / 38,084|
|Gốc, chỉ giữ 16|74,135 / 82,537 / 7,116 / 73,860|75,858 / 73,551 / 5,176 / 36,850|
|Gốc, bù đều|75,140 / 82,524 / 7,102 / 70,612|75,804 / 73,578 / 5,144 / 36,830|
|Gốc, tráo ID|73,992 / 82,339 / 7,017 / 64,077|75,535 / 73,111 / 4,979 / 35,621|
|Gốc, phục hồi|74,904 / 82,233 / 7,144 / 72,457|75,526 / 73,407 / 5,317 / 38,236|
|Gốc, đọc chéo thật|76,594 / 82,316 / 7,039 / 72,397|75,508 / 73,436 / 5,207 / 37,252|
|Bốn bản đủ từ|78,619 / 85,054 / 5,600 / 56,687|78,900 / 76,858 / 4,553 / 32,622|
|Bốn bản, chỉ giữ 16|76,271 / 85,313 / 5,508 / 54,931|79,297 / 77,087 / 4,427 / 31,005|
|Bốn bản, bù đều|77,255 / 85,302 / 5,529 / 52,598|79,252 / 77,109 / 4,427 / 31,356|
|Bốn bản, tráo ID|76,310 / 85,189 / 5,424 / 48,507|79,054 / 76,738 / 4,356 / 30,546|
|Bốn bản, bỏ ngoài đường chéo|75,804 / 84,620 / 5,847 / 56,920|78,248 / 75,673 / 4,735 / 35,643|
|Bốn bản, phục hồi|77,229 / 85,111 / 5,635 / 54,826|79,050 / 76,965 / 4,585 / 32,542|
|Bốn bản, đọc chéo thật|78,867 / 85,172 / 5,543 / 54,634|79,050 / 77,020 / 4,443 / 31,901|

Đọc chéo thật thay đổi +1,61 / −0,20 so chia đều ở bốn bản. Việc phục hồi mười sáu giá trị cần cho mỗi cặp khác với xấp xỉ phân bố trên toàn bộ từ điển. Dùng ước lượng so với chia đều, precision tại hạng 100 ảnh đúng đầu thay đổi −0,22 [−0,34, −0,12] / −0,17 [−0,62, 0,31]. Ở phần ảnh đúng còn lại, chênh +0,01 [−0,48, 0,53] / −0,01 [−0,48, 0,49]. Chưa lấy lại mức tăng ở phần sau đã thấy khi [biết giá trị thật](TAIL_SIDE_RESULTS.md).

## Chẩn đoán xấp xỉ

- Sai số L1 phần sau so xác suất thật trung bình 0,809 / 0,827 khi chia đều và **0,687 / 0,725** khi khôi phục. Tráo vector từ cho sai số 1,070 / 1,098. Bỏ các tương quan giữa từ trong ma trận Gram làm sai số tăng lên 1,160 / 1,216.
- Thành phần log trung bình hàm mũ được đặt bằng cận dưới 0 thực tế đạt trung bình 1,84 / 1,80. Chuẩn nghiệm xấp xỉ là 28,96 / 28,74 so chuẩn 90 của logit đầu vào. Số từ chạm trần trung bình 5,51 / 6,27. Điều kiện ban đầu trên phân bố thật có sai số dưới 6×10⁻¹³, hệ xấp xỉ có sai số dưới 7×10⁻¹⁴ và khối lượng dư lệch dưới 1,3×10⁻¹⁵. Không suy rộng sang mọi cách mã hóa 64 byte.
- Hàng chỉ giữ 16 từ photo lên 79,30 ở Ext-2 nhưng giảm xuống 76,27 ở Ext-1. Không ghép điểm tốt nhất từ hai hàng và không đề xuất biến thể mới bằng cách điều chỉnh ngưỡng.

## Kiểm chứng

Dùng training-free.ipynb trên A100 với cache từ [lần chấm bốn bản](NAME_REMOVAL_RESULTS.md). Từ thư mục đầu ra với ab_src trong PYTHONPATH chạy `python -u ../patchstudy/hidden_grade.py`. Dữ liệu 64 byte mỗi photo chỉ là đầu vào của bộ giải với từ điển cố định. Mã đánh giá dựng các phân bố tạm trong RAM và chấm trên ma trận đặc, không tuyên bố về tốc độ hay bộ nhớ triển khai. Dựng lại từng cặp từ pixel, thêm, bỏ, nhân bản, đảo thứ tự các ảnh và thay sketch khác, gồm ảnh mạnh. Có 12 cặp mỗi split cho gốc và bốn bản. Lệch điểm dưới 1,30×10⁻⁶ và chênh so với cộng theo từng ID dưới 1,6×10⁻¹⁶ trên mẫu. Đã chấm lại 14 hàng bằng KD-SBIR, 9 tiến trình, chênh AP và P dưới 0,000021 điểm, giữ ảnh trùng, seed 42 cho hoán vị và bootstrap ghép lớp 10.000 lần. Hai split đã dùng phát triển. Không mở TU-Berlin.

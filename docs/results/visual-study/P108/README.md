# P108 · Chọn patch và đọc vector cuối tương tác với nhau

**Loại giả thuyết phần chung từ MLP 11 làm sai key.** Bỏ thành phần đã dự đoán làm mAP giảm 0,645 [−1,035 · −0,258], 21/25 lớp giảm. Tuy vậy, thay đổi lợi ích của query cố định khi chuyển từ đầu ra CLS sang thông điệp patch là −5,681 điểm [−7,018 · −4,425], âm ở 25/25 lớp. Chưa tách được ảnh hưởng của phép cộng CLS, bias, MLP và chuẩn hóa cuối. [P109](../P109/plan.md) kiểm tra từng thành phần và đo biên cosine trước khi xếp hạng.

## Đối chứng gốc và bước can thiệp

| Cách đọc | mAP@all | mAP@200 | So với mốc liền kề đã nêu |
|---|---:|---:|---|
| CLIP | 30,161 | 42,341 | Mốc cosine |
| AR | 48,085 | 65,744 | +17,924 so CLIP [15,221 · 20,644] |
| FAR | 59,186 | 73,837 | +11,101 so AR [8,522 · 13,865] |
| NP | 63,739 | 75,240 | +15,654 so AR [12,144 · 19,384] |
| FP | 69,159 | 77,421 | +5,420 so NP [3,028 · 7,983] |
| B_K | 68,514 | 77,507 | −0,645 so FP [−1,035 · −0,258] |

AR bỏ self tại hàng CLS attention cuối và chuẩn hóa lại 49 patch. FAR thay query tự nhiên bằng query từ CLS đầu vào. NP và FP lần lượt dùng query tự nhiên và cố định để đọc riêng thông điệp các patch qua phần tuyến tính. FP là đối chứng zero-data tái lập, khác mốc có ảnh seen. B_K bỏ tích của thành phần MLP chung và biến thiên nghịch đảo độ lệch chuẩn trên đường key. [Kế hoạch và công thức](plan.md) · [Mọi hàng](metrics.csv) · [So sánh ghép](paired.json).

## Tại sao loại

B_K sửa 650.852.590 và phá 665.087.241 cặp theo thứ tự KD. [Nếu chỉ tính đổi dấu nghiêm ngặt](strict.json), hai số là 650.845.548 và 665.080.575. Trong 200 vị trí đầu có 143.678 lượt đúng đi vào và 147.965 đi ra. AP tăng ở 4.838 sketch và giảm ở 9.341. Hiệu ứng ở cả hai phía riêng đều âm. B_K thua tráo vị trí 0,506 điểm và thua can thiệp lên value 0,665. Khôi phục độ lớn logit vẫn giảm 0,651 điểm so FP. Không dùng 69,180 của riêng value làm ứng viên vì Δ=0,021 [−0,072 · 0,119].

Kết quả bất ngờ là ảnh đúng đầu tiên thường lên hơn xuống (1.752 so 1.041). Phần AP từ vị trí đúng đầu tiên tăng 0,00067 điểm nhưng các vị trí đúng khác mất 0,64539. Riêng nhóm photo đúng ban đầu sau 1.000 theo **CLIP** mất 0,581 điểm so FP. Ví dụ (tệp cục bộ) lấy gần trung vị của từng nhóm tăng hoặc giảm. Với sketch ô n04507155_200-1, đổi CLIP → FP đưa ảnh đúng đầu từ hạng 117 lên 9 nhưng AP từ 4,57 xuống 2,93. Với ngựa n02374451_9225-3, ảnh đầu giữ hạng 1 nhưng AP từ 57,23 lên 97,90. Trên toàn bộ truy vấn, 38,941 trong 38,998 điểm tăng của FP so CLIP thuộc về các vị trí đúng ngoài vị trí đầu.

Độ rộng (tệp cục bộ) · Tương tác (tệp cục bộ) · [Theo lớp](classes.csv) · Bộ ba (tệp cục bộ) · [Quyết định](gates.json). Khoảng tin cậy ghép lớp 10.000 lần seed 42 chỉ để phát triển. FP khớp lịch sử 69,159. Không suy ra nguyên nhân là nền hoặc nét vẽ.

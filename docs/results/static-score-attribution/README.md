# Từ B1 trực tiếp đến cấu hình đầy đủ, phần nào cần mốc seen?

Giữ nguyên đầu đọc tĩnh 49 patch ở mọi điều kiện. Trạng thái ban đầu là [B1 và cosine patch trực tiếp nhân với trùng từ CLS](../reference-free-read/README.md). Trạng thái cuối là [phương pháp đã khóa](../static-patch-read/README.md). Đo 16 tổ hợp thay bốn thành phần, tính chênh lệch trên từng sketch và lấy trung bình qua đủ 24 thứ tự thêm. Không chọn cấu hình từ các hàng trung gian.

1. Thay trùng từ gốc bằng phân bố sketch cục bộ có prior B1 và phản chiếu, kết hợp phân bố photo sau phản chiếu. Biểu thức này tự nó chỉ phụ thuộc ảnh đang mã hóa và từ điển.
2. Thay cosine B1 gốc bằng nhánh text có phản chiếu và hình học đối ngẫu từ mốc.
3. Thay cosine ảnh–ảnh trực tiếp bằng cosine cùng đầu đọc có chuẩn hóa từ mốc.
4. Nhân hệ số hiệp phương sai trong cơ sở từ mốc.

| Thay đổi | mAP Ext-1 | mAP Ext-2 | Tỷ lệ trúng ít nhất một photo đúng lớp, điểm phần trăm |
|---|---:|---:|---:|
| Bằng chứng từ | +0,990 [0,138, 2,036] | +1,781 [0,121, 3,681] | −1,021 / −0,521 |
| Hình học text | +0,089 [0,004, 0,193] | +0,101 [−0,052, 0,259] | +0,021 / −0,050 |
| Chuẩn hóa thị giác | +0,353 [−0,641, 1,548] | +0,562 [−0,669, 1,879] | +0,354 / +0,595 |
| Hiệp phương sai | −0,050 [−0,186, 0,087] | +0,214 [−0,016, 0,446] | +0,021 / −0,025 |
| Tổng | +1,381 [−0,326, 3,647] | +2,657 [0,017, 5,850] | −0,625 / 0,000 |

Khi giữ cả ba thay đổi còn lại, thêm chuẩn hóa thị giác làm mAP tăng 0,179 / 0,360 điểm. Các khoảng 95% của riêng thành phần này đều chứa 0. Thêm bằng chứng từ sau cùng tăng 0,747 / 1,626. Mức tăng theo mAP có thể đi kèm giảm tỷ lệ trúng ít nhất một ảnh ở top K.

Chỉ thay bằng chứng từ, giữ nguyên hai cosine ban đầu và bỏ hiệp phương sai, cho 76,969 / 75,635 mAP trên pilot, so với 75,742 / 73,697 ban đầu và 77,124 / 76,354 với cả bốn thay đổi. Đây là trạng thái 1000. Dù biểu thức không phụ thuộc mốc, chương trình phân rã này có tải mốc để tính các tổ hợp khác. Cần chạy riêng đường mã không nhận mốc từ pixel trên toàn bộ hai split. Không dùng pilot làm số báo cáo cuối.

[Ext-1](results/score-sketchy_1.json) · [Ext-2](results/score-sketchy_2.json) · [Mã chấm](../../../experiments/static_score_attribution/study.py) · [Mã kiểm tra](../../../experiments/static_score_attribution/verify.py). Cùng CLIP ViT-B/32 đóng băng, seed 42, Kaggle T4, 800 / 672 sketch, đủ 17.100 / 12.552 photo kể cả bản trùng. Các khoảng 95% lấy mẫu lại theo lớp 5.000 lần. Không hiệu chỉnh nhiều phép thử. Hai đầu được kiểm tra theo từng dòng với lần chấm đủ hai split.

```powershell
python -m experiments.static_score_attribution.verify
```

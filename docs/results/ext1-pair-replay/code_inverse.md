# Từ vector từ có thể giải lại CLS, nhưng quy tắc ghép đã thay đổi

18/12/2026 · Ext‑1 phát triển · research/semantic-code-identifiability tại e04f01ef · Tesla T4. [Kế hoạch](code_inverse-plan.md) · [GPU giải mã](../../../experiments/ext1_pair_replay/code_inverse.py) · [GPU ghép](../../../experiments/ext1_pair_replay/code_pair.py) · [Dữ liệu giải mã](code_inverse.npz) · [Dữ liệu ghép](code_pair.npz) · [CPU](../../../experiments/ext1_pair_replay/code_inverse_report.py) · [Bảng](code_inverse.txt)

## Kiểm tra phép chiếu

Gọi T là ma trận text ứng với miền của ảnh, C là phép trừ trung bình theo tên. Dot với từng hàng của T dùng cùng x là CLS sau projection và chuẩn hóa. Đặt p là posterior với prior μ, $z_w=p_w\sqrt{\mu_{\min}/\mu_w}$. Do mẫu số softmax chung cho mọi tọa độ,

$$C(\log z-\tfrac12\log\mu)=100 CT x.$$

Nếu CT có 512 cột độc lập thì có nghiệm duy nhất trong số thực. Điều này cũng đúng cho bất kỳ tập con đủ hạng khi tâm được tính trong tập con. [Wang, Popel và Sulam, CPAL 2025](https://proceedings.mlr.press/v280/wang25b.html) đã mô tả ánh xạ khả nghịch tới không gian concept trong CBM-zero. Không coi việc dùng nghịch đảo giả là đóng góp mới. Phần kiểm tra ở đây đo độ ổn định và hành vi ghép nguồn của đúng mã z đã chấm.

| Miền | Số tọa độ | Hạng | Số điều kiện | Trung vị sai số L2 | Lớn nhất |
|---|---:|---:|---:|---:|---:|
|Sketch|601|512|282.432|0,006525|0,043787|
|Photo|601|512|276.319|0,005669|0,034117|
|Sketch|33.121|512|74.066|0,000305|0,001735|
|Photo|33.121|512|70.216|0,000233|0,001317|

**Trượt tiêu chí khôi phục chính xác đã đặt.** Trên bảng đủ, 428 sketch và 60 photo có sai số ít nhất 0,001. Không có tọa độ bằng 0. Chạy lại phép tạo z từ cache chuẩn, bộ giải chỉ nhận z, T và μ. Việc đo sai số và đối chiếu thứ hạng dùng x gốc sau đó. Trong cùng một lượt đánh giá, dùng đủ 14.179 sketch, 17.100 ảnh giữ trùng.

[Thiết kế kiểm tra số học](code_precision-plan.md) · [GPU](../../../experiments/ext1_pair_replay/code_precision.py) · [Dữ liệu](code_precision.npz) · [CPU](../../../experiments/ext1_pair_replay/code_precision_report.py) · [Kết quả](code_precision.txt)

Trên bảng đủ, 99,78% tổng lỗi bình phương của sketch và 99,82% của photo nằm dọc hướng kỳ dị nhỏ nhất. Trị tuyệt đối cosine giữa hai hướng là 0,999996. Khi chỉ đổi tích ảnh–text và softmax sang double, vẫn lưu z dưới dạng float32, sai số cực đại giảm còn 3,97 × 10⁻⁶ và 4,37 × 10⁻⁶. Giữ double toàn bộ cho cực đại 1,75 × 10⁻⁷ và 3,30 × 10⁻⁷. Đây là kiểm tra chẩn đoán, không thay bộ chấm gốc.

## Xếp hạng một chiều và ghép hai ảnh

Chọn hai nguồn khác nhau cùng lớp i, j và hai sketch q, r từ hai nguồn đó. So tổng điểm ghép đúng với tổng điểm ghép chéo. Xét mọi cặp và mọi bản vẽ, trọng số bằng nhau cho mỗi nguồn. Đây là phép thử sau chấm, không dùng truy vấn khác khi retrieval. Cột một chiều đo xác suất ảnh nguồn thắng một trong 99 đối thủ còn lại cùng lớp. Cột ghép đúng có mức ngẫu nhiên 50%. Chỉ số Top 1 chỉ xét 100 nguồn, mức ngẫu nhiên 1%. Hai cột ghép và Top 1 dùng tích ở độ chính xác cao để giảm ảnh hưởng hòa. AP và cột thắng 99 nguồn cho các đầu đọc CLS, log và z dùng điểm của bộ chấm gốc, nửa điểm khi hòa trong phép so cặp. R dùng phép so riêng đã kiểm tra ở double.

| Biểu diễn | mAP lớp | Thắng 99 nguồn | Ghép đúng theo tổng | Top 1 nguồn |
|---|---:|---:|---:|---:|
| CLS gốc |30,161|55,614%|71,319%|2,092%|
| CLS giải từ z |30,161|55,614%|71,318%|2,092%|
| Log trừ prior, trừ trung bình, L2 |39,841|56,558%|67,587%|2,513%|
| R thuần ảnh |72,526|62,376%|71,825%|3,454%|
| z |78,014|54,923%|58,701%|1,471%|

CLS giải từ z chênh −0,000015 mAP và −0,000147 điểm phần trăm thắng nguồn so với CLS gốc. z tăng 47,853 mAP so với vector giải lại, nhưng chênh một chiều −0,692 [−1,895, 0,777] điểm phần trăm chưa tách khỏi 0. Không đủ cơ sở nói việc dùng z làm giảm đáng tin chỉ số này so với CLS. R tăng 6,761 [5,428, 8,126] điểm một chiều so với CLS nhưng chênh ghép +0,506 [−0,457, 1,535] chưa rõ.

## Bất biến khi đổi độ dài từng ảnh

Với K dương, biên ghép log bằng $\log K(q,i)+\log K(r,j)-\log K(q,j)-\log K(r,i)$. Khi nhân mỗi hàng hoặc cột với một hằng số dương tùy ý thì biên giữ nguyên. Vì thế [đổi độ dài z](refine_audit.md) có thể thay đổi AP lớp rất mạnh nhưng không thể thay biên này. Kiểm tra trực tiếp với chuẩn L1 và L2 cho sai số đồng nhất thức tối đa 7,11 × 10⁻¹⁴. Cả ba cách đều ghép đúng 61,918%. So với biên cộng CLS, chênh −9,401 [−11,186, −7,558] điểm phần trăm, giảm 25/25 lớp. Dùng log cho z vì có phân tích nhân tử, còn CLS dùng biên cộng tương ứng với log của exp(cosine). Đổi loại biên có thể thay kết quả ghép mà không đổi thứ tự một chiều. Không xem 9,401 là phần giảm mAP.

Kết quả gợi ý cần xem lại sự tương tác giữa các từ khi đo cặp. Không thể quy chênh lệch thứ hạng cho việc mất vĩnh viễn thông tin CLS tại phép chiếu text. Phép thử chỉ nói về CLS đầu ra, không suy ra liệu CLS có giữ toàn bộ hình dạng có ở các patch. Bootstrap ghép 25 lớp, 5.000 lần, seed 42, cố định gallery, cùng tập phát triển.

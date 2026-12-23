# Cải thiện truy hồi có đi cùng thu hẹp sai lệch sketch–photo?

**Không có một quan hệ đơn điệu trên sáu cấu hình đã xét.** Chuẩn cột tĩnh tăng 1,082 điểm mAP, độ tách lớp tăng ở cả hai miền, còn thay đổi về độ khớp hướng tương đối chưa rõ. Đối chứng căn có dấu toàn ảnh tăng 1,040 điểm mAP so với bình phương cosine ngay cả khi độ khớp tương đối giảm. Không chọn phương pháp bằng cách tối đa hóa một số đo khoảng cách miền.

## Cách đọc

Gọi S và P là độ phân biệt giữa lớp ở sketch và photo. Đo tích vô hướng của hiệu trung bình hai lớp, một hiệu từ nửa nguồn A và một hiệu từ nửa B, rồi chia hai. D dùng chính phép đo trên độ lệch sketch trừ photo của từng lớp. L đo biên trong miền chéo. Các vector ảnh được chuẩn hóa trước khi lấy trung bình và mỗi nguồn có cùng trọng số. Hệ thức $L=(S+P-D)/2$ đúng từng cặp lớp và từng mẫu bootstrap. Độ khớp tương đối là $L/\sqrt{SP}$ sau khi lấy trung bình trên các cặp. Xem [công thức, giả thuyết và kiểm tra](crossed-protocol.md).

[Đặt vấn đề về cách đọc đặc trưng](https://arxiv.org/abs/2609.36101) trong nghiên cứu ảnh–text cho thấy lý do nên tách chỉ tiêu hình học khỏi chỉ tiêu tác vụ. Ở đây cùng một bộ mã hóa thị giác xử lý hai dạng ảnh. [Phân tích trước](disjoint.md) đo hướng và độ dài trung bình lớp của một biểu diễn tại nhiều tầng. Phép đo hiện tại đối chiếu sự thay đổi của chính những cấu hình đã có điểm, dùng cùng hai nửa nguồn.

## Các biểu diễn đã chấm trên Ext‑1

| Mô tả | mAP | Khoảng cách² tới ảnh nguồn | S | P | D | L | Khớp tương đối |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-prefix | 69,159 | 1,0159 | 0,3920 | 0,4733 | 0,1863 | 0,3395 | 0,7882 |
| Chuẩn cột tĩnh | 70,241 | 1,0303 | 0,4026 | 0,4811 | 0,1883 | 0,3477 | 0,7900 |
| Chuẩn theo ảnh | 70,193 | 1,0291 | 0,4019 | 0,4803 | 0,1883 | 0,3470 | 0,7897 |
| Tích ngoài toàn ảnh | 69,155 | 1,4416 | 0,3273 | 0,3709 | 0,2527 | 0,2228 | 0,6394 |
| Căn có dấu toàn ảnh | 70,196 | 1,5178 | 0,2953 | 0,3331 | 0,2379 | 0,1952 | 0,6225 |
| Căn có dấu, moment cục bộ ở sketch | 71,183 | 1,5302 | 0,2714 | 0,3331 | 0,2203 | 0,1921 | 0,6389 |

So trong từng nhóm ba dòng. Ba dòng đầu là vector 512 chiều, ba dòng cuối là ma trận 512 × 512. Không dùng khác biệt thang đo giữa hai nhóm làm bằng chứng. mAP và khoảng cách bình phương đến ảnh nguồn có trọng số đều theo truy vấn. Mỗi ảnh nguồn ở phép đo hình học theo lớp có trọng số bằng nhau. So từng điểm ảnh nguồn với bản ghi cũ, sai số lớn nhất trong 85.074 trường hợp dưới 0,00000092. Khi chỉ đổi sketch, khối ma trận Gram phía photo không đổi.

## Phân rã thay đổi biên xuyên miền

W đo phần do thay đổi độ phân biệt lớp trong hai miền. G dương khi lệch riêng theo lớp giảm. Tổng W và G bằng thay đổi của L. Đây là các số đo hình học, không phải đóng góp mAP. Khoảng đồng thời 95% kiểm soát 12 so sánh theo Bonferroni, bootstrap 50.000 lần, seed 42.

| Thay đổi | W [95%] | G [95%] | Δ khớp tương đối [95%] |
|---|---:|---:|---:|
| Tĩnh trừ fixed | +0,00915 [+0,00585, +0,01206] | −0,00099 [−0,00188, +0,00004] | +0,00184 [−0,00048, +0,00418] |
| Theo ảnh trừ tĩnh | −0,00074 [−0,00132, −0,00017] | +0,00002 [−0,00034, +0,00031] | −0,00032 [−0,00093, +0,00023] |
| Căn toàn ảnh trừ tích ngoài thô | −0,03492 [−0,03947, −0,03054] | +0,00738 [+0,00478, +0,00996] | −0,01685 [−0,02380, −0,00985] |
| Moment cục bộ ở sketch trừ căn toàn ảnh | −0,01197 [−0,01689, −0,00698] | +0,00882 [+0,00362, +0,01463] | +0,01640 [−0,00085, +0,03677] |

- Chuẩn cột tĩnh cải thiện biên phân lớp trong từng miền. Dữ liệu chưa ủng hộ lời giải thích rằng lợi ích của nó đến từ thu hẹp lệch riêng theo lớp.
- Căn có dấu toàn ảnh thu nhỏ cả độ tách lớp lẫn chênh lệch hai miền. Phần độ tách lớp giảm mạnh hơn khiến khớp tương đối giảm. Chỉ đo D sẽ bỏ sót điều này.
- So bản căn có dấu ở cả hai cấu hình, dùng moment theo vị trí ở sketch làm G dương và mAP tăng khoảng 0,988 điểm. Ở phép so AP bổ sung, 17/25 lớp tăng với khoảng mô tả [−0,228, +2,183] điểm mAP. Cận dưới cho độ khớp tương đối vẫn âm sau điều chỉnh. Chưa đủ để gọi là cải thiện đồng đều căn chỉnh hai miền. Không thay đổi quyết định loại thử nghiệm 13 hay 14.

Tất cả phép đo trên tập phát triển. Khoảng tin cậy có điều kiện trên ảnh hiện có. Chỉ số theo nguồn không yêu cầu bỏ hay ghép các hàng trùng ở bất cứ lần truy hồi nào. Không suy ra khả năng chuyển sang bộ dữ liệu độc lập.

[Bốn hiệu mAP bổ sung](crossed-ap.csv) dùng cùng 50.000 lần lấy mẫu lại lớp, các khoảng 95% riêng lẻ chỉ dùng cho diễn giải. Khác biệt nhỏ ở hai đầu khoảng với bảng ứng viên gốc đến từ số lần lấy mẫu lại. Không dùng các khoảng bổ sung để đổi tiêu chí loại ban đầu.

[Bảng đầy đủ](crossed.csv) · [Khoảng cho 12 hiệu](crossed-contrasts.csv) · [Ảnh nào được cải thiện](cohort.md) · [Mã CPU](../../../experiments/ext1_visual_error_audit/crossed_report.py) · [Tái lập](reproduce-direction.md)

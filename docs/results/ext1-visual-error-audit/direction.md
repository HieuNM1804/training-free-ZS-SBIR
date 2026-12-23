# Một vector thay thế có giữ được thông tin giúp phân biệt photo?

**Kết quả trên Sketchy Ext‑1.** Trong moment bậc hai của sketch, phần gắn với một hướng duy nhất giải thích khoảng 83% chênh lệch tổng bình phương khi so các photo gần bằng điểm. Tuy nhiên, bỏ phần còn lại làm mất **0,864 mAP [0,383, 1,357]**. Tín hiệu đo trên sketch riêng lẻ chưa dự báo được lớp nào hưởng lợi. Không chọn thuật toán theo lớp hay theo độ tập trung của sketch.

Đây là chẩn đoán của [ứng viên thứ 13](bilinear-results.md) sau khi đã loại. Giữ 14.179 truy vấn, 17.100 photo gồm các bản trùng, không dùng seen hoặc text. Không thử một phương pháp mới ở đây. Các phép đo trong phần này áp dụng cho moment thô 70,330. Không tự động mở rộng sang đối chứng căn có dấu 71,183.

## 1. Tách phần gắn với hướng toàn ảnh

Với M có 49 hàng là các thông điệp của sketch đã chia cho chuẩn tổng và u là hướng của tổng đó, đặt $C=M^\top M$. [Đồng nhất thức hạng một](direction-protocol.md) tách C thành $bb^\top+R$, trong đó $b=Cu/\sqrt{u^\top C u}$ và $Ru=0$. Hướng b xác định duy nhất phần hạng một đảm bảo ma trận còn lại triệt tiêu u. Không phải hướng tối ưu cho mọi mục tiêu. Cách tách này liên quan tới [Nyström cho ma trận nửa xác định dương](https://proceedings.neurips.cc/paper/2017/hash/4558dbb6f6f8bb2e16d03b85bde76e2c-Abstract.html). [DOLG](https://arxiv.org/abs/2108.02927) cũng phân biệt tín hiệu cục bộ và toàn cục theo tính vuông góc trong một mô hình học. Ở đây dùng phép tách chính xác trên một đầu đọc cố định để đo phần nào quan trọng cho AP.

| Hướng hạng một | Phần R | mAP | P@100 | Nguồn top 10 (%) |
|---|---|---:|---:|---:|
| u | Bỏ | 69,155 | 76,854 | 3,759 |
| b | Bỏ | 69,466 | 76,168 | 3,449 |
| u | Giữ | 69,963 | 77,521 | 3,569 |
| b | Giữ | 70,330 | 76,784 | 3,315 |

Mốc ở đây là bình phương cosine, khác mốc cosine 69,159 khoảng 0,004. Đã kiểm tra cả hai hàng đầu mút có cùng AP, P@100, số ảnh đứng trước, số đồng hạng và điểm nguồn từng truy vấn với lần thử gốc. Phần R tạo khác biệt khi đã dùng b. Chênh lệch giữa chỉ đổi hướng và chỉ giữ R là −0,497 [−1,654, +0,680]. Chưa đủ bằng chứng để xếp hạng hai tác động theo độ lớn.

Lấy trung bình hai thứ tự bật từng phần, mức tăng 1,175 điểm chia thành +0,339 cho thay đổi hướng và +0,836 cho R. Đây là phân bổ thay đổi AP theo bốn đối chứng, không phải trọng số thuật toán. Trong 4.570.801 cặp đúng đã ghép với photo sai ở cùng cosine, tổng bình phương có chênh lệch trung bình 0,001476. Thay đổi hướng giải thích 0,001227, phần R giải thích 0,000249, sai khác do nội suy nhỏ hơn 0,00000002 về độ lớn trung bình. Hiệu giữa hai phần tại cùng cosine là +0,000978 [0,000296, 0,001681]. Kết luận từ các cặp gần bằng điểm không thay được kiểm tra trên toàn bộ gallery.

Ba khoảng chính trong phần này dùng 50.000 bootstrap ghép theo 25 lớp, Bonferroni cho ba kiểm tra, seed 42. [Bốn cấu hình](direction.csv) · [Chênh lệch](direction-effects.csv) · [Từng lớp](direction-classes.csv).

## 2. Thay đối tác bằng chính sketch có đủ không?

Ở [phép đo có đối tác](support.md), độ tập trung gắn với đúng và sai sau chấm. Giờ chỉ chiếu thông điệp lên u của chính sketch. Dùng đối của số ô ủng hộ hiệu dụng và tổng độ lớn phần âm. Với 87,92% sketch, đại lượng thứ hai bằng 0. Làm lại phép đo chéo giữa hai nửa nguồn theo lớp và phép so thứ tự trong nhóm bản vẽ cùng nguồn. Mỗi ô dưới là hệ số với khoảng đồng thời 95% đã hiệu chỉnh cho tám kiểm tra.

| Tín hiệu riêng sketch | Đại lượng cần giải thích | Giữa 25 lớp, Spearman | Cùng nguồn, Kendall tau-a |
|---|---|---:|---:|
| Tập trung | Tập trung khi gặp photo đúng | −0,029 [−0,536, +0,488] | −0,057 [−0,091, −0,022] |
| Tập trung | Thay đổi AP | −0,010 [−0,493, +0,502] | −0,080 [−0,114, −0,045] |
| Phần âm | Phần âm khi gặp photo đúng | +0,009 [−0,446, +0,413] | −0,056 [−0,119, −0,017] |
| Phần âm | Thay đổi AP | −0,140 [−0,630, +0,422] | −0,033 [−0,056, −0,016] |

Có 35.852 cặp bản vẽ ở 2.499 nguồn đủ đối chứng. Hòa tính 0. Cả hai tín hiệu đều không đạt điều kiện có tương quan dương ở cả hai cấp. Việc hai thước đo cần danh tính đối tác khi phân tích giải thích một phần rủi ro khi dùng chúng làm quy tắc thích nghi từng ảnh. [Số liệu](direction-proxy.csv).

## 3. Thông tin còn lại liên quan đến cặp ô nào?

Đặt $p=Mu/\|Mu\|$ và $c=Mg$ cho vector photo g. Mỗi sketch có 1.176 cặp ô. Có thể viết chính xác

$$
g^\top Rg=\sum_{i<j}(p_i c_j-p_j c_i)^2.
$$

Dùng [kiểm tra theo kích thước vector cặp](direction-pairs-protocol.md), trừ mức chênh lệch kỳ vọng nếu từng nhóm nhận phần tín hiệu tỷ lệ với tổng bình phương độ dài vector cặp trong cùng sketch. Đơn vị trong bảng là $10^{-6}$ của chênh lệch điểm đã trừ kỳ vọng. Cột cuối tính tổng trên cặp đảo có trọng số chi phí AP rồi lấy trung bình truy vấn. Không phải điểm mAP.

| Nhóm cặp ô | Tỷ phần độ lớn ở mẫu ghép | Ghép cùng cosine [95%] | Mọi cặp đảo theo chi phí [95%] |
|---|---:|---:|---:|
| Cả hai ô có nét | 93,76% | +0,70 [−5,35, +6,25] | +0,47 [−1,77, +2,69] |
| Một ô có nét, một ô phẳng | 6,14% | −0,68 [−6,18, +5,35] | −0,46 [−2,65, +1,73] |
| Chung cạnh | 31,47% | +15,05 [−1,23, +33,46] | +4,49 [−2,40, +12,84] |

Nhóm chung cạnh có thể trùng hai nhóm trước. Bonferroni cho sáu phép thử, 50.000 bootstrap theo lớp. Không khoảng nào loại được 0. Không có lý do từ các đối chứng này để thêm quy tắc chọn ô theo nét hay vị trí. Chưa loại trừ tác động của quan hệ ngữ nghĩa hoặc tương quan ở các tầng trước. [Bảng theo nhóm](direction-pairs.csv) · [Tái lập](reproduce-direction.md)

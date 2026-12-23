# Đổi hướng của một vector có giải thích được lợi ích khi khớp theo vùng?

Chẩn đoán sau khi [ứng viên thứ 13](bilinear-results.md) đã bị loại. Không chọn thêm ứng viên, dò tham số, ghép điểm hoặc thay quyết định cũ. Chỉ dùng fixed-prefix và moment thô từ một lượt CLIP trên từng ảnh, cùng 14.179 sketch, 17.100 photo, đủ hàng trùng Ext‑1. Mọi thống kê theo lớp, ảnh nguồn và đối tác chỉ dùng sau khi tính điểm.

## 1. Một phân rã xác định từ chính sketch

[GCLIP](https://arxiv.org/abs/2502.06818) đặt vấn đề giữ thông tin toàn cục khi sửa đặc trưng cục bộ. [Token Condensation](https://arxiv.org/abs/2410.14729) cho thấy việc chọn token có tác động tới căn chỉnh ảnh và text. Với SBIR, câu hỏi ở đây là liệu khác biệt đo được khi ghép cùng cosine cần nhiều hướng hay chỉ một hướng khác trong cùng không gian. Dùng đồng nhất thức Nyström hạng một, liên quan đến phép xấp xỉ ma trận nửa xác định dương trong [Tropp và cộng sự, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/4558dbb6f6f8bb2e16d03b85bde76e2c-Abstract.html). Chọn hướng cố định theo ảnh thay cho phép chiếu ngẫu nhiên. Không tuyên bố đây là xấp xỉ hạng một tối ưu.

Với M gồm 49 thông điệp theo hàng đã chia cho chuẩn tổng, u là vector đơn vị gốc của sketch, g là vector photo. Đặt

$$
C=M^\top M,\quad a=u^\top C u>0,\quad b=Cu/\sqrt{a},\quad R=C-bb^\top.
$$

Ma trận R bằng $M^\top(I-pp^\top)M$ với $p=Mu/\|Mu\|$, nên nửa xác định dương và $Ru=0$. Bốn phép đo theo ma trận dùng cùng cách tính đánh giá. Mỗi phép đo lấy $g^\top H g$, trong đó

$$
H_{00}=auu^\top,\quad H_{10}=bb^\top,\quad H_{01}=auu^\top+R,\quad H_{11}=C.
$$

00 và 10 dùng bình phương cosine để tránh hệ số thừa chung từng sketch. 01 và 11 dùng cùng mẫu số $\|C\|_F$. Đây là kiểm tra loại từng phần trong một biểu diễn. 00 phải tái lập đối chứng global, 11 phải tái lập sketch của lần thứ 13 theo từng truy vấn. Kiểm tra hai cách tính R trực tiếp. Phân bổ thay đổi AP theo trung bình hai thứ tự bật từng phần, lấy tổng phải khớp AP11 trừ AP00.

Giả thuyết là đổi hướng từ u sang b mang lại nhiều hơn phần R. Đo chênh lệch đóng góp hai phần (tương đương AP10 trừ AP01). Đo thêm AP11 trừ AP10 để xác định phần mất khi chỉ giữ một hướng. Trên đúng 4.570.801 cặp ở [phía sketch](support-protocol.md), tách tổng bình phương thành phần một hướng và phần còn lại. Dùng cùng nội suy, so chênh lệch hai phần sau khi trừ mốc $a(u^\top g)^2$ ở phần một hướng. Ba đối chiếu chính dùng khoảng đồng thời Bonferroni 95%, 50.000 bootstrap cụm 25 lớp, seed 42. Hai đại lượng AP dùng trọng số theo truy vấn, phép ghép theo nguồn và lớp. Không chuyển bất kỳ đối chứng nào thành phương pháp. Nếu dấu không nhất quán, giữ riêng kết luận từng thước đo.

## 2. Dự báo bằng một sketch độc lập

Tính đóng góp của mỗi thông điệp theo chính hướng u của sketch. Hai tín hiệu đã khóa là đối của số ô hiệu dụng ủng hộ và tổng độ lớn phần âm, cùng định nghĩa như [kiểm tra theo đối tác](support-protocol.md). Mỗi tín hiệu được kiểm tra với tỷ lệ thắng tương ứng theo chiều quan sát của lần trước và với AP11 trừ AP00. Không học chiều, ngưỡng hay bộ chọn dựa trên kết quả.

- Giữa lớp, kiểm tra Spearman hoán đổi hai nửa theo nguồn như [phân tích trước](support-link-protocol.md).
- Trong cùng nguồn, với mỗi cặp bản vẽ đo dấu tích hai chênh lệch. Hòa tính 0. Lấy trung bình theo cặp trong nguồn, nguồn trong lớp rồi 25 lớp. Đại lượng này bằng Kendall tau-a trung bình, đo sự thay đổi của cách vẽ khi giữ ảnh mẫu.
- Điều chỉnh Bonferroni đồng thời cho tám kiểm tra. Chỉ coi bằng chứng cùng chiều ở cả hai cấp nếu cả hai cận dưới dương cho đúng cặp tín hiệu và đích. Cùng nguồn chỉ xét nguồn có từ hai bản vẽ. Không trích xuất đặc trưng hoặc chọn cách truy hồi theo các cặp đó.

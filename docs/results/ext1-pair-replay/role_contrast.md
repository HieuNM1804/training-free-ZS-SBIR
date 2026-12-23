# Tách truyền nội dung và co thông điệp trong CLIP

22/12/2026 · Sketchy Ext‑1 phát triển · `research/cls-conditional-contrast` nền `4922e206` · Hai Tesla T4 · CLIP ViT‑B/32 khóa. [Thiết kế và nguồn](role_contrast-plan.md) · [Mã trích xuất](../../../experiments/ext1_pair_replay/role_contrast.py) · [Đối chứng photo](../../../experiments/ext1_pair_replay/role_contrast_photo.py) · [Kiểm tra đại số](../../../experiments/ext1_pair_replay/check_role_contrast.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_contrast_report.py) · [Bảng](role_contrast.txt) · [Sketch](role_contrast.npz) · [Photo](role_contrast_photo.npz).

**Đường CLS → patch → CLS ở hai block cuối đang giúp z xếp hạng theo lớp ở cả hai miền.** Độ dịch chuyển của biểu diễn khi chặn đường truyền dự báo sketch dễ hay khó, nhưng chưa dự báo được lợi ích của chính đường truyền này. Không dùng độ nhạy để quyết định giữ hay bỏ tín hiệu.

## Hai cơ chế xuất hiện đồng thời

Trong một head, đặt bᵢ là attention của patch i dành cho CLS, c là value CLS và uᵢ là trung bình value theo attention chỉ giữa các patch. Khi cho phép đọc CLS, đầu ra thay đổi dᵢ=bᵢ(c−uᵢ). Muốn tách phần có cùng hướng và biên độ tỉ lệ với b, chiếu trực giao ma trận d lên họ bᵢv. Kết quả

$$
m=\frac{\sum_i b_i^2u_i}{\sum_i b_i^2},\quad
B_i=b_i(c-m),\qquad L_i=b_i(m-u_i).
$$

Khi b bằng 0 quy ước cả hai bằng 0. B truyền cùng một hướng tới các patch. L co các thông điệp uᵢ về tâm m với tỷ lệ bᵢ, không cần đọc value c. B+L bằng d. Tích Frobenius bằng 0 vì tổng bᵢLᵢ bằng 0. Gốc value không ảnh hưởng hai hạng. Trực giao được đảm bảo ở đầu ra từng head trước phép chiếu. Phân rã này không phân loại head hoặc tuyên bố độc lập sau các tầng phi tuyến.

Câu hỏi xuất phát từ [phân tích CLS đọc lại patch](role_return.md). [Ma và cộng sự](https://arxiv.org/html/2611.40443v1) can thiệp cạnh đi từ CLS tới patch. [Fesser và cộng sự](https://arxiv.org/abs/2606.08105) phân biệt cách token thu hút attention có thể hạn chế cập nhật hoặc phát thông tin. Điểm cụ thể ở đây là tách hai tác dụng cùng lúc theo phép chiếu với b thực của mỗi head và đo tác dụng tới AP của từng miền. Đây là phân tích cơ chế, chưa phải một đóng góp phương pháp truy hồi.

## Tác dụng tới toàn bộ thứ hạng

Tại block 11, giữ nguyên cập nhật CLS. Thay đúng thông điệp từng patch rồi tính đầy đủ residual, MLP, block 12 và z. Thực hiện riêng phía sketch và photo. Mỗi điều kiện chỉ dùng một đầu ra mỗi ảnh. Không cộng điểm, không huấn luyện, không chỉnh từ điển. Sử dụng đủ 14.179 sketch, 17.100 photo bao gồm cả bản trùng. Mỗi hàng là một lần chấm độc lập, cùng baseline.

| Thông điệp | Sketch @all | Sketch @200 | Photo @all | Photo @200 |
|---|---:|---:|---:|---:|
| u, chỉ đọc patch |76,003|79,426|74,571|79,638|
| u + B |77,608|80,930|77,554|80,858|
| u + L |77,096|80,312|76,088|80,149|
| u + B + L, gốc |78,014|81,106|78,014|81,106|

B chiếm trung bình 94,27% bình phương chuẩn thay đổi ở sketch và 88,00% trên gallery photo trước chiếu. Tuy nhiên, mức đóng góp vào AP không theo tỷ lệ đó. Gọi A₀, Aᵦ, Aₗ, A₁ là kết quả bốn hàng. Tác dụng trung bình của B trên hai thứ tự khôi phục là (Aᵦ−A₀+A₁−Aₗ)/2. Tác dụng của L tính tương tự.

| Hiệu ứng mAP@all | Chỉ can thiệp sketch [CI95] | Chỉ can thiệp photo [CI95] |
|---|---:|---:|
| Khôi phục cả hai |+2,011 [0,973, 3,080]|+3,443 [2,243, 4,860]|
| Trung bình B |+1,261 [0,490, 2,055]|+2,454 [1,534, 3,580]|
| Trung bình L |+0,750 [0,426, 1,070]|+0,989 [0,699, 1,309]|
| B trừ L |+0,511 [−0,048, 1,095]|+1,465 [0,795, 2,307]|
| Tương tác A₁ + A₀ − Aᵦ − Aₗ |−0,688 [−0,875, −0,511]|−1,058 [−1,358, −0,759]|

Tại @200, hiệu B trừ L là +0,618 [−0,063, 1,377] cho sketch và +0,710 [−0,136, 1,902] cho photo. Phép thử đặt trước về B chiếm ưu thế ở cả hai độ sâu **không đạt**. Hai tác dụng cùng dương ở @all. Tương tác âm cho thấy khôi phục một phần khi phần kia đã có đem lại lợi ích nhỏ hơn trung bình khi khôi phục từ u. Độ cong của AP, softmax hoặc MLP đều có thể gây ra kết quả này. Chưa thể quy về một tầng.

## Dịch chuyển CLS có dự báo được lợi ích không?

So bản vẽ dịch chuyển CLS nhiều hơn với bản còn lại trên 2.193 cặp có cùng ảnh nguồn và số ô lặp. Chênh AP gốc là +6,009 [3,688, 8,459]. Chênh sau khi bỏ cả hai phần là +6,068 [3,836, 8,501]. **Chênh lợi ích là −0,059 [−0,564, 0,480]**. Dùng cả 35.852 cặp cũng cho khoảng chứa 0. Một dấu hiệu đi cùng chất lượng truy hồi có thể vẫn tồn tại sau khi đã loại hẳn cơ chế dùng để đo dấu hiệu đó.

## Trần khi chọn trạng thái

[Kế hoạch hậu kiểm](role_contrast_bound-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_contrast_bound_report.py) · [Bảng](role_contrast_bound.txt).

Ngay cả khi biết trước AP để chọn tốt nhất trong đúng bốn trạng thái cho **mỗi sketch**, mức tăng tối đa trên Ext‑1 là 1,121 mAP so với z. Chọn trạng thái theo lớp, dù biết nhãn, trần còn 0,404. Nếu thay riêng toàn bộ gallery theo mỗi truy vấn trong đối chứng phi thực tế, trần là 0,335. Đây là cận chính xác cho tập quyết định hữu hạn trên dữ liệu này. Không cộng hai cận, không suy rộng sang các phép biến đổi khác, không dùng lựa chọn có nhãn trong hệ thống. Dừng phát triển bộ chọn trạng thái.

Mọi khoảng dùng bootstrap ghép 25 lớp 5.000 lần seed 42, giữ gallery cố định. Sai số phân rã d dưới 4,2 × 10⁻¹⁵, sai số so đầu ra khi bỏ trực tiếp CLS khỏi nguồn phát tới patch dưới 2,4 × 10⁻⁷, sai số so evaluator gốc trên các hàng kiểm tra dưới 2,4 × 10⁻⁷. Đầu mút z gốc khớp AP mỗi truy vấn và tổng từng lớp ở hai quy trình độc lập.

# Đổi miền đối chiếu làm thay đổi lớp gây nhầm theo bản vẽ

22/12/2026 · `research/matched-rival-shift` trên `4922e206` · Kaggle Tesla T4 · CLIP ViT-B/32 · Sketchy Ext‑1 phát triển · [Kế hoạch](role_rivalshift-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_rivalshift.py) · [Fixed-prefix](../../../experiments/ext1_pair_replay/role_rivalshift_fixed.py) · [Mã phân tích](../../../experiments/ext1_pair_replay/role_rivalshift_report.py) · [Bảng](role_rivalshift.txt) · [R](role_rivalshift.npz) · [Fixed](role_rivalshift_fixed.npz).

**Ngay cả khi vẽ cùng một vật thể, thay đổi phân bố lỗi giữa các lớp âm khi tra từ sketch sang photo vẫn phụ thuộc nhiều vào từng bản vẽ.** Với R, phần riêng của bản vẽ chiếm 56,92% tích chéo đo được ở hai nửa danh tính đối chiếu. Với fixed-prefix, phần này là 55,24%. Không diễn giải các tỷ lệ này thành tỷ lệ mAP đã mất.

## Đo trên cùng vật thể

Dùng [thước đo A](role_domainswap.md) với khối lượng bằng nhau cho từng nguồn sau khi đã tính điểm. Truy vấn là 14.179 sketch. S và P lần lượt là hai miền đối chiếu có chung 2.500 nguồn. Mỗi lần chia tách 100 vật thể mỗi lớp thành hai nửa 50 vật thể, chia hoàn toàn giống nhau ở hai miền. Loại ảnh cùng danh tính khỏi đóng góp thống kê bằng trọng số 0. Hai nửa dùng chung tập truy vấn. Các mAP chính thức trước đó luôn dùng 17.100 photo, giữ cả trùng lặp.

Gọi w là trọng số, Z là khối lượng dương của truy vấn, M(p) là tổng khối lượng mục đạt ít nhất điểm của mục dương p. Phân bổ phần mất 1−A lên mỗi lớp âm j bằng

$$ L_j=\sum_{p\text{ dương}}\frac{w_p}{Z M(p)}\sum_{n\in j}w_n\mathbb{1}[s_n\geq s_p]. $$

Khối lượng đồng điểm được tính chung. Cộng L qua các lớp âm khôi phục 1−A. Tính D = L(P)−L(S) rồi trừ trung bình 24 lớp âm trên từng truy vấn. Tính D₁ và D₂ trên hai nửa, đo cùng một thay đổi qua tích chéo. Phép tách theo cấp lồng nhau dùng trọng số đều trong nguồn, giữa 100 nguồn mỗi lớp và giữa 25 lớp.

- K là trung bình D₁ᵀD₂ trên các sketch.
- T là trung bình của tích chéo sau khi lấy trung bình D trong mỗi nguồn.
- C là trung bình của tích chéo sau khi lấy trung bình D trong mỗi lớp.

C, T−C và K−T cộng đúng thành K nhờ tuyến tính. Có thể có thành phần âm. Đây là mô tả thống kê, không khẳng định độc lập giữa các mức. Tích chéo mượn ý tưởng từ [nghiên cứu so sánh hình học biểu diễn](https://arxiv.org/abs/2007.02789). Các phép chuẩn hóa truy hồi dựa vào ngân hàng truy vấn và gallery như [DBNorm](https://aclanthology.org/2023.emnlp-main.652/) không tham gia suy luận ở đây.

## Tỷ trọng trong K theo phần trăm

| Cách đọc | Chung theo lớp C | Nguồn trong lớp T−C | Bản vẽ trong nguồn K−T | K×10⁴ |
|---|---:|---:|---:|---:|
| R, seed 42 |20,89 [16,38, 25,78]|22,18 [19,86, 24,45]|56,92 [52,73, 60,99]|124,009|
| R, seed 43 |20,84|22,15|57,01|125,130|
| Fixed-prefix, seed 42 |22,47 [18,20, 26,76]|22,30 [20,13, 24,48]|55,24 [51,54, 59,33]|121,944|
| Fixed-prefix, seed 43 |22,38|22,27|55,35|123,596|

Tại seed 42, kiểm tra chính (K−2T) × 10⁴ đạt 17,175 [6,817, 26,886] ở R và 12,768 [3,785, 22,061] ở fixed-prefix. Chỉ tính tích chéo giữa hai nguồn khác nhau cùng lớp cho phần chung tương ứng 20,67% và 22,24%. Khi không trừ trung bình, tỷ lệ trong nguồn vẫn là 56,11% và 54,35%.

Khác biệt K × 10⁴ giữa R và fixed-prefix là +2,066 [−5,102, 9,889], dù A trung bình với photo tăng 3,508 điểm từ fixed-prefix sang R. Độ lớn của thay đổi phân bổ lỗi chưa cho biết cách đọc nào tốt hơn. Hiệu quả truy hồi cần đo trực tiếp.

## Khả năng diễn giải sai

D có thể lớn ngay cả khi các lớp âm cùng tăng theo một hệ số khác nhau giữa các bản vẽ. [Phép kiểm tra đảo thứ tự nghiêm](role_rivalorder-plan.md) xử lý trường hợp này. Kết quả hiện tại cũng chưa định danh nét vẽ, bối cảnh, tỷ lệ hay một đường cụ thể trong CLIP.

Các khoảng 95% ghép theo lớp truy vấn, 5.000 lần seed 42, cố định danh tính đối chiếu. Hai lần chia nửa dùng chung dữ liệu. Các bản sao cùng nội dung có thể nằm ở những ID khác nhau. Không xóa hoặc hợp nhất chúng. Sai số khôi phục A trên từng sketch so với lần trước dưới 2,7 × 10⁻¹⁵. [Kiểm thử](../../../experiments/ext1_pair_replay/check_role_rivalshift.py) so với cộng trực tiếp từng cặp, bao gồm đồng điểm và số bản vẽ không đều.

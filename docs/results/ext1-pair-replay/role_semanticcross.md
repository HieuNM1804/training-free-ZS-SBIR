# Hai vai trò trong z bù được một phần sai lệch giữa sketch và photo

22/12/2026 · Chẩn đoán Sketchy Ext‑1 · `research/semantic-role-contrast` nền `4922e206` · Hai T4 · [Kế hoạch](role_semanticcross-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_semanticcross.py) · [Truy vấn đối chứng](../../../experiments/ext1_pair_replay/role_semanticcross_f.py) · [Phân tích](../../../experiments/ext1_pair_replay/role_semanticcross_report.py) · [Bảng đủ](role_semanticcross.txt) · [D](role_semanticcross.npz) · [F](role_semanticcross_f.npz).

**Dùng câu đúng miền làm giảm một phần chênh lệch về lượng lỗi do từng lớp ảnh sai gây ra cho cùng một truy vấn.** Mức tác động riêng của mẫu câu nhỏ hơn thay đổi do ảnh. Thí nghiệm này cố định hai câu có sẵn.

D là câu “a drawing of a {t}.”, F là “a photo of the {t}.”, giữ nguyên 33.121 tên và tiên nghiệm. Truy vấn là cùng một sketch gốc trong hai lượt riêng biệt. Ở phía đối chiếu, S là bản vẽ và P là photo, ghép đúng 2.500 nguồn. [Chỉ số A](role_domainswap.md) đo precision theo ngưỡng ở các vật thể cùng lớp, cân đều nguồn và bỏ lợi ích khớp đúng nguồn truy vấn bằng trọng số 0. Không thay mAP chính thức. Mỗi ô được tính riêng. Kết quả trung bình hai nửa seed 42.

| Câu phía truy vấn | SD | SF | PD | PF | Đúng trừ ngược vai trò ở phía đối chiếu [CI95] |
|---|---:|---:|---:|---:|---:|
| D |70,148|68,667|80,419|80,696|+0,879 [0,420, 1,415]|
| F |66,250|64,732|75,582|75,771|+0,853 [0,420, 1,330]|

Với truy vấn D, lợi ích của dùng câu đúng vai trò ở tập đối chiếu là +1,481 [0,322, 2,974] với sketch và +0,277 [−0,380, 0,905] với photo. Hai miền không có bằng chứng mạnh như nhau. Khi giữ PF và chỉ thay mẫu câu trên sketch truy vấn từ F sang D, A tăng 4,925 điểm. Hai câu khác cả danh từ chỉ miền lẫn mạo từ. Không suy rộng hiệu quả sang tất cả mẫu câu hay các bộ khác.

## Tách sai lệch về các đối thủ

Từ tổn thất theo lớp âm đã trừ trung bình trên từng sketch, đặt V là tác dụng đổi ảnh đối chiếu S→P, trung bình qua hai mẫu câu. T là tác dụng đổi câu D→F, trung bình qua S và P. Khi dùng câu theo đúng miền, hiệu PF−SD bằng V+T. Khi đảo hai câu, PD−SF bằng V−T. Dùng [K là tích chéo trên hai nửa danh tính](role_rivalshift.md), tỷ lệ 10⁴ trong bảng dưới đây.

| Truy vấn | K(V) | K(T) | K(V+T) | K(V−T) | Chênh đúng trừ ngược [CI95] |
|---|---:|---:|---:|---:|---:|
| D |150,22|16,80|142,49|191,54|−49,05 [−73,21, −28,56]|
| F |186,92|19,35|170,52|242,03|−71,51 [−96,57, −48,85]|

So với V riêng, K giảm 7,73 [0,07, 16,36] phía truy vấn D và 16,40 [6,71, 27,09] phía F. Với seed 43, hướng hiệu ứng lặp lại. Mức giảm so với V riêng khi chỉ nhìn trung bình trong lớp vẫn có CI chứa 0. Riêng thành phần đối xứng giữa các cặp lớp, đúng trừ ngược là −3,324 [−7,667, 0,443] với truy vấn D. Không kết luận sai lệch đối xứng đã được xử lý. CI95 ghép 25 cụm lớp truy vấn, 5.000 lần seed 42, cố định danh tính đối chiếu.

Sai số phân bổ mất A dưới 3,2 × 10⁻¹⁵. Đầu mút z khớp các tổng lớp của [thử nghiệm trước](role_rivalorder.md). [Phép thử tiếp theo](role_span-plan.md) phân biệt phần của vai trò câu thực hiện được bằng phép đổi tọa độ của ảnh và phần nằm ngoài không gian logit của câu kia.

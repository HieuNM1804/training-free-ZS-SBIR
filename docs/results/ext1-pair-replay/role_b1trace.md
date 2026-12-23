# Khi nào CLS cho phép đọc ra tên hữu ích?

22/12/2026 · `research/b1-name-trajectories` · Nền `4922e206` · Ext‑1 phát triển · [Thiết kế](role_b1trace-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_b1trace.py) · [Photo](../../../experiments/ext1_pair_replay/role_b1trace_photo.py) · [Kiểm tra số học](../../../experiments/ext1_pair_replay/role_b1trace_audit.py) · [Báo cáo](../../../experiments/ext1_pair_replay/role_b1trace_report.py) · [Bảng 25 vị trí](role_b1trace.txt) · [Sketch](role_b1trace.npz) · [Photo](role_b1trace_photo.npz) · [Đối chiếu](role_b1trace_audit.npz).

**Bác bỏ giả thuyết block cuối làm mất tín hiệu có ích trên tổng thể.** Vẫn có các lần đổi tên gây hại, nhất là ở MLP cuối. Khi dùng cùng phép chiếu và LayerNorm cuối, phần tăng lớn nhất của điểm tên đầu đến từ lần ghi attention 12. Đầu đọc này có thể chưa phù hợp với các tầng trước. Đây là kết quả về khả năng truy cập qua một đầu đọc cố định.

Giữ một lần ảnh RGB, CLS tại đầu vào và sau từng phép cộng residual. Với mỗi trong 25 vị trí, dùng ln_post, phép chiếu của checkpoint, rồi thứ tự 601 tên từ B1 và W₀. H là AP khi lấy một tên đứng đầu tìm trên toàn bộ 17.100 photo, xem [định nghĩa](role_b1atoms.md). Cột photo thay sketch bằng photo nguồn, có trong gallery. Nó chỉ để đối chiếu. [Kiểm tra tách nửa](role_b1paired.md) đánh giá ảnh hưởng dùng chung nguồn ở phép đọc cuối.

| Vị trí | B1 sketch H | W₀ sketch H | B1 photo H | W₀ photo H |
|---|---:|---:|---:|---:|
| Đầu vào |4,51|5,35|4,51|7,26|
| Sau MLP 10 |8,70|5,51|11,88|12,52|
| Sau attention 11 |24,91|22,79|52,36|49,52|
| Sau MLP 11 |14,83|10,63|40,91|42,64|
| Sau attention 12 |57,51|58,29|81,04|81,23|
| Sau MLP 12 |58,40|60,84|81,19|84,13|

Đối với sketch, chênh H của cả block 12 là +43,564 [36,533, 50,272] ở B1 và +50,205 [43,132, 56,941] ở W₀, dương 25/25 lớp. Diện tích thiếu hụt R giảm 21,319 [16,815, 25,843] và 28,380 [22,861, 34,162]. Thay đổi H ở photo trừ ở sketch có CI chứa 0. Không có bằng chứng block 12 tạo ra khoảng cách quan sát cuối cùng. CI95 ghép 25 lớp 5.000 lượt, seed 42, giữ nguyên đủ 14.179 sketch và 17.100 photo gồm bản trùng.

### Lợi ích và thiệt hại khi đổi tên đầu

Ở B1, attention 12 làm H tăng gộp 43,185 và mất gộp 0,511. MLP 12 tăng gộp 4,645 và mất gộp 3,756, chênh ròng +0,890 [−1,536, 3,621]. Ở W₀, các cặp tương ứng là 48,050 và 0,390 rồi 5,770 và 3,226. Nếu biết đáp án và có thể chọn tên tốt nhất trong tất cả các tên từng đứng đầu qua 25 vị trí, kể cả CLS chưa nhận ảnh, điểm chỉ đạt 64,172 ở B1 và 65,839 ở W₀. Cả hai thấp hơn cách dùng phân bố đầy đủ gốc. Loại hướng chỉ chọn một tên từ quỹ đạo CLS.

Một câu hỏi khác là tác dụng của MLP 11. Ở cả B1 và W₀, nó làm giảm mạnh H tại chỗ, nhưng còn thay đổi cách đọc ở block 12. [Phép thử hai đường](role_b1penult-plan.md) tách tác dụng cuối cùng của hai vai trò. Việc phân tích các thành phần của CLIP qua text có tiền lệ ở [Gandelsman và cộng sự](https://arxiv.org/abs/2310.05916). [Second-order lens](https://arxiv.org/abs/2406.04341) đã phân biệt tác dụng qua attention với tác dụng trực tiếp.

### Kiểm tra đọc lại

CLS cuối khớp từng bit với cache gốc ở cả hai miền. H cuối khớp từng lớp. Lúc so R cuối ở W₀ phía sketch, nhân ma trận theo lô 64 và nhân cùng lúc toàn bộ ảnh cho logit lệch tối đa 6,87 × 10⁻⁵. Trên cùng tensor CLS gốc, 3.920 sketch có thay đổi ở các hạng dưới, không có trường hợp đổi tên đầu. R lệch 0,0000224 điểm, hai cách nhân tái tạo được đúng hai kết quả trước. Dùng lô 64 ở cả 25 vị trí. Không chọn độ chính xác để tăng điểm.

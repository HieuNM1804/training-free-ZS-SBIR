# Kết quả và cơ chế lỗi trên Sketchy Ext‑1

[Đối chứng hai miền trên cùng mã](mass_swap.md) cho 72,041 mAP khi dùng moment điều kiện trên cả hai miền. Hiệu ứng của phép chia theo attention lớn hơn ở photo.

[Kiểm tra cách đọc photo](bisector.md) cho 72,293 mAP với phép chiếu và 72,393 với đối chứng trung điểm. Chưa có lợi ích riêng của phép chiếu.

[Đối chứng mới trên 123.750 cặp nguồn](mass_vote.md) tách phần ưu tiên chung và phần phân biệt nguồn. Phần chung tăng ở 25/25 lớp, kể cả sau khi kiểm tra bằng các bản vẽ khác nhau. [Bảng chuyển đổi](mass_winner.md) và [phép tách hạng một](mass_schur.md) dùng cùng dữ liệu phát triển.

[Đối chứng trên mọi cặp nguồn bác bỏ cách giải thích thuần theo lớp](mass_agree.md)

[Ưu tiên ảnh trong cùng lớp](mass_winner.md) · [Phần dư trực giao](mass_schur.md) · [Kiểm tra dấu](mass_sign.md)

[Phần phương sai giữa patch làm tăng mAP theo lớp đồng thời làm giảm khả năng ghép đúng nguồn](mass_path.md)

17/12/2026. Chỉ dùng Ext‑1 phát triển. CLIP ViT‑B/32 đóng băng, 14.179 sketch và đủ 17.100 photo, gồm cả ảnh trùng. Trích độc lập từng ảnh, không augmentation, tên lớp hay ảnh seen trong các MVP dưới đây. Thí nghiệm trên Kaggle Tesla T4, phân tích lại trên CPU. Nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Khoảng 95% dùng bootstrap ghép 5.000 lần theo 25 lớp truy vấn, seed 42, gallery cố định. Các khoảng thăm dò chưa hiệu chỉnh cho số giả thuyết đã thử.

[Ghép hai sketch và hai nguồn](mass_pairs.md) cho thấy tăng mAP theo lớp đi kèm giảm 2,078 điểm phần trăm ghép đúng bằng cosine. [Phân tích độ nhạy](mass_bounded.md) cho thấy kết luận thay đổi theo thang đo.

## Quyết định

[Moment bậc hai có điều kiện](mass.md) vẫn dẫn đầu nhóm thuần ảnh với 71,633 mAP và 78,477 P@100. Với xác suất đọc patch bᵢ và đóng góp đã nhân attention mᵢ, thay tổng tích ngoài bằng Σᵢ mᵢmᵢᵀ/bᵢ ở sketch. [Lý do](mass-plan.md) là giữ nguyên kết quả nếu chia một khối xác suất thành hai phần cùng nội dung. Đây là bất biến khi chia khối lượng trong phép gộp, chưa chứng minh bất biến khi thay đổi ảnh.

| Đối chứng | Δ mAP của moment | Khoảng 95% |
|---|---:|---:|
| Fixed-prefix 49 patch F zero-data, 69,159 | +2,474 | [1,278, 3,730] |
| Mốc lịch sử 69,389 có whitening bằng dữ liệu seen | +2,243 | [−0,144, 4,776] |
| Gram cùng đầu đọc | +0,449 | [−0,055, 0,962] |
| B1 trên Ext‑1 | +2,830 | [−1,627, 8,030] |

Điểm tuyệt đối qua 71,39 nhưng chênh so mốc lịch sử chưa ổn định. So trực tiếp với Gram cũng chưa tách được lợi ích riêng của thay đổi mới. Loại theo ngưỡng đã đặt. Không tuning. Xem [ba dạng mất AP và ca ảnh](pair_barrier.md) và [đối chứng theo thứ tự attention](ordinal_summary.md).

## Vì sao cần cẩn thận khi khử một thành phần chung

[Chiếu value](routing_value.md) trên `research/routing-value-projection` giữ attention của 12 head, chỉ trừ khỏi đầu ra phần value khôi phục tuyến tính từ log attention đã trừ trung bình vị trí. mAP còn 66,968 khi trừ ở sketch, 69,548 khi trừ ở photo và 67,586 khi trừ ở cả hai. Loại MVP. Riêng can thiệp photo tăng 0,389 [−0,079, 0,845] so F.

[Đối chứng phản chiếu](routing_mirror.md) cho hai dịch chuyển cùng góc quanh vector F theo hai chiều ngược nhau. Với từng đại lượng, đo nửa chênh giữa phép trừ và phản chiếu. Cố định ảnh nguồn và đối thủ sai đứng cao nhất theo F. [Mã phân tích hậu nghiệm](../../../experiments/ext1_pair_replay/routing_contrast_report.py) và [toàn bộ khoảng tin cậy](routing_contrast.txt).

| Bên can thiệp | AP, điểm | Cosine ảnh nguồn | Cosine ảnh sai | Biên nguồn trừ sai |
|---|---:|---:|---:|---:|
| Sketch | −1,437 | −0,00324 | +0,00747 | −0,01071 |
| Photo | +0,645 | +0,01618 | +0,00941 | +0,00677 |
| Photo trừ sketch | +2,082 | +0,01941 | +0,00194 | +0,01748 |

Chênh hiệu ứng theo chiều giữa hai miền là +2,082 điểm [0,699, 3,461]. **Đây là tương phản thí nghiệm, không phải mức tăng mAP của một phương pháp.** Với biên nguồn trừ sai, chênh dương ở 23/25 lớp. Ảnh nguồn có chênh +0,01941 [0,01485, 0,02406] còn phía ảnh sai chỉ +0,00194 [−0,00237, 0,00645]. Việc ảnh nguồn được lợi tương đối đáng chú ý hơn giả thuyết chỉ giảm điểm của đối thủ. Ảnh nguồn là một ảnh cùng lớp, trong khi AP tính mọi ảnh cùng lớp. Góc được ghép trong từng ảnh, chưa ghép giữa hai miền. Kết quả chưa xác định nền, chất liệu hay hình dạng là nguyên nhân. Kiểm tra tiếp trên các ảnh đúng khác đã cho thấy giới hạn của cách giải thích này.

## Kiểm tra lại bằng AP trên mọi ảnh đúng

[Tách lớp và ảnh nguồn](routing_class.md) cho thấy nửa hiệu ở photo +0,645 AP đi cùng −0,521 điểm phần trăm tỷ lệ thắng của nguồn trong lớp. Ở [các cặp đảo trong F](routing_common.md), khoảng 96% chênh biên cosine trung bình giữa hai miền cũng xuất hiện với sketch của 23 lớp ngoài cặp. Khi [tính cả các cặp đúng bị phá và đổi thứ tự ảnh đúng](routing_switch.md), chênh AP 2,082 gồm +1,613 phần chung, +0,553 [0,257, 0,850] phần riêng và −0,084 do đổi thứ tự ảnh đúng. Giả thuyết phần riêng có CI chứa 0 bị bác bỏ. Đây là phân tích có nhãn của phép can thiệp bị loại.

[Chẩn đoán ở F gốc](routing_base.md) cho thay đổi +3,274 khi giữ thứ tự các ảnh đúng và dùng 23 lớp ngoài cặp, không phải mAP. [MVP giao attention](receiver.md) trừ phần chung trong từng ảnh chỉ đạt 69,912. Loại.

## Các đối chứng đã loại

- [Ảnh sai lặp giữa nhiều lớp](cross_distractor.md) gây chi phí AP vượt kỳ vọng 2,293 điểm khi khớp lớp và từ dự đoán. [Khi là ảnh đúng](distractor_trade.md), chúng thắng 58,25% cặp khớp. Không dùng cờ này để truy hồi.
- [Đọc từng head](crossover.md), [đổi hướng ở patch](context_flip.md) và [kiểm tra cộng tính](context_sum.md) cho thấy lợi ích cục bộ có thể đổi dấu khi gộp cả ảnh. Chọn theo nhãn trong đối chứng theo ngữ cảnh chỉ đạt 70,813.
- [Oracle lỗi mới](risk_oracle.md) có lợi khi [tách lớp sai](risk_split.md), nhưng [khớp thêm AP](risk_extra.md) chỉ còn +0,128 [−0,047, 0,330]. Xem thêm [bỏ head](omission.md), [thiên lệch ghép cặp](match_bias.md), [tự tương đồng](self_pull.md) và [thứ tự patch](held_order.md).

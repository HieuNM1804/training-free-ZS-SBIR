# Phân biệt ảnh nguồn suy giảm ở đâu trong CLIP?

18/12/2026 · Ext‑1 phát triển · research/within-source-direction tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4. [Kế hoạch](direction_layers-plan.md) · [GPU](../../../experiments/ext1_pair_replay/direction_layers.py) · [Dữ liệu](direction_layers.npz) · [CPU](../../../experiments/ext1_pair_replay/direction_layers_report.py) · [12 block và các đối chứng](direction_layers.txt)

**Block cuối tăng khả năng ghép ảnh nguồn. Mức giảm lớn nhất trong các bước cuối xuất hiện khi chuyển từ cosine của CLS sang log tích của vector ngữ nghĩa.** Dữ liệu chưa cho thấy sự suy giảm này đặc hiệu với hướng nét cục bộ.

Giữ cố định hai photo nguồn khác nhau cùng lớp rồi thay đổi cặp sketch tương ứng. Mỗi lớp có 4.950 cặp photo, mỗi cặp có trọng số như nhau. Mỗi lượt so ghép đúng với ghép chéo, hòa cho nửa. Đây là [đo phân biệt hai nguồn](code_inverse.md), chỉ dùng sau khi mã hóa độc lập, không dùng hai sketch để truy hồi.

L là khối lượng biên trên 49 ô, O là hướng biên chung, J là phần hướng từng ô còn lại sau khi trừ hướng chung phân bổ theo khối lượng biên. [Cách đo biên](shape_trace.md) chỉ dựa trên đầu vào gốc. Với U là kết quả ghép bằng một trong ba phép đo biên và V là kết quả của CLIP, đặt $p=E[U]$ trong một cặp nguồn. Từng cột cuối báo $100\sum\mathrm{Cov}(U,V)/\sum p(1-p)$ tính trong từng cặp rồi gộp. Với U nhị phân, đó là chênh tỷ lệ ghép đúng của V giữa lúc U đúng và U sai, cân theo $p(1-p)$. Hòa được chia nửa cho mỗi phía. Cách làm giữ mức độ dễ khác nhau giữa các cặp nguồn ngoài phần chênh.

| Đầu ra | Ghép đúng (%) | Chênh theo L | Chênh theo O | Chênh theo J |
|---|---:|---:|---:|---:|
| Block 1 |51,20|−0,57|0,16|−0,81|
| Block 6 |64,30|3,05|2,84|1,37|
| Block 10 |71,70|2,55|1,08|2,80|
| Block 11 |70,39|2,15|1,27|2,86|
| Block 12 |73,21|2,12|1,45|2,92|
| Sau ln_post |73,23|2,28|1,54|2,74|
| CLS sau projection |71,32|2,23|1,59|2,47|
| Log tích z |61,92|1,43|0,58|1,78|
| Covariance theo μ |69,70|1,81|1,38|2,39|

- Block 12 so với 11 tăng 2,816 điểm phần trăm [1,768, 3,841]. Sau đó ln_post đổi +0,027 [−0,222, 0,261] và projection đổi −1,915 [−2,335, −1,506]. Không có bằng chứng từ phép đo này để bỏ block cuối.
- Chênh CLS trừ log tích z là 9,401 [7,558, 11,186]. Độ đồng biến với J giảm 0,688 [0,037, 1,354], nhưng mức giảm của J trừ của L là −0,121 [−0,822, 0,592] và trừ của O là −0,318 [−0,966, 0,325]. Với [covariance theo μ](code_dominance.md) trừ log tích z, chênh theo J là 0,608 [−0,001, 1,221]. Điều kiện về tính đặc hiệu đã đặt trước không đạt.
- Riêng J ghép đúng 78,24% hai nguồn. Bản vẽ dựa trên ảnh cụ thể, nên bố cục và tư thế có thể hỗ trợ ghép. Không suy ra J đạt mAP lớp tương ứng hay cần đưa J vào thuật toán.

Đầu CLS sau projection khớp từng ảnh với cache, sai số lớn nhất 0. Lượt đầu gặp một photo không có gradient biên. Giữ ảnh và dùng vector 0 như phép đo gốc. Lượt kế tiếp dừng do gọi sai module chứa hàm ghép, sau đó sửa import và đối chiếu lại với [bài kiểm tra CPU](../../../experiments/ext1_pair_replay/check_code.py). Ba đầu ra cuối khớp từng lớp với ba phép đo độc lập đã lưu ở ngưỡng 10⁻⁸. Bootstrap ghép 25 lớp, 5.000 lượt, seed 42, gallery cố định. Các CI là riêng từng phép đối chiếu, không hiệu chỉnh đồng thời. Chênh giữa các đầu đọc bao gồm cả thay đổi hình học phép so sánh. Đây là liên hệ quan sát, chưa tách được tác động nhân quả riêng của nét, texture hoặc nền.

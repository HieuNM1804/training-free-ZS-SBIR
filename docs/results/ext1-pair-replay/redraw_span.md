# Các hướng biến thiên theo patch mang nhiều tín hiệu phân biệt lớp

18/12/2026 · research/within-image-redraw-subspace tại e04f01ef40504c31c564b8cfdf6853175ac83488 · T4 · Ext‑1 phát triển. [Kế hoạch và nguồn](redraw_span-plan.md) · [GPU](../../../experiments/ext1_pair_replay/redraw_span.py) · [Tổng theo lớp](redraw_span.npz) · [CPU](../../../experiments/ext1_pair_replay/redraw_span_report.py) · [Bảng đầy đủ](redraw_span.txt)

**Loại giả thuyết cần xóa các hướng biến thiên theo patch để giảm độ nhạy với bản vẽ.** Biến thiên này có thông tin về cách vẽ khác nhau trên cùng ảnh nguồn. Nhưng nó còn trùng mạnh hơn với hướng khác nhau giữa các nguồn và giữa các lớp. Kết quả mới chưa cho phép xác định các hướng này gây nhầm hay phân biệt tốt khi truy hồi.

## Chẩn đoán không dùng ảnh neo trong cặp cần dự báo

Với a là một sketch, lấy $p_{hi}$ là attention từ CLS ở head h đến patch i trong block 12. Trừ khỏi từng value $v_{hi}$ trung bình $m_h$ của head đó sau khi điều kiện trên 49 patch. B gồm ma trận out_proj, trừ trung bình kênh, nhân gain và chiếu ra 512 chiều. Bỏ các bias. Xét ma trận 49 hàng

$$R_i=B\,\mathrm{concat}_h[p_{hi}(v_{hi}-m_h)],\qquad J(R,D)=512\frac{\|RD^\top\|_F^2}{\|R\|_F^2\|D\|_F^2}.$$

R biểu thị phần nhạy với thay đổi tương đối trọng số của từng vị trí trong nội bộ attention, giữ tổng theo head. D là tập các chênh CLS chuẩn hóa của những ảnh **khác a**. J bằng 1 theo kỳ vọng khi hướng chênh đẳng hướng không phụ thuộc R. Với N, U, F lần lượt dùng phân bố gốc, đều, truy vấn cố định, cả ba giữ tổng từng head. R khác với [moment theo độ dài](radial.md) dùng làm descriptor trước đây.

| Đích của chênh D | N | U | F |
|---|---:|---:|---:|
| Các bản vẽ khác cùng nguồn với a |11,633|8,859|10,684|
| Các cặp bản vẽ cùng nguồn ở 99 nguồn còn lại cùng lớp |10,731|8,585|9,527|
| Giữa trung bình nguồn của a và các nguồn khác cùng lớp |17,409|13,827|14,808|
| Giữa tâm lớp của a và từng lớp còn lại |33,324|30,740|22,629|

Chênh hai hàng đầu ở N là +0,902 [0,281, 1,580]. Hiệu đó trừ hiệu tương ứng ở U là +0,628 [0,367, 0,901]. Hàng một trừ ba là −5,776 [−7,839, −3,877]. Hàng một trừ bốn là −21,691 [−27,877, −16,165], âm ở 25/25 lớp. Nếu encoder có sẵn một số hướng chung mạnh, chênh hai lớp có thể lớn kể cả khi dùng sketch neo khác lớp. [Đối chứng hoán vị lớp](redraw_contrast.md) kiểm tra cụ thể điều đó trước khi suy ra giá trị truy hồi.

Dùng 14.164 sketch từ 2.492 nguồn có ít nhất ba bản để một ảnh dự báo được chênh giữa hai ảnh còn lại. Tất cả ảnh vẫn có mặt trong cache, không thay benchmark. Trừ tâm từng nhóm và cân đều nguồn, kiểm tra bằng vét cạn các cặp cùng nguồn cho một neo mỗi lớp, sai số tối đa 3,56 × 10⁻¹⁴. CLS gốc khớp tuyệt đối, sai số tách hàng tối đa 6,39 × 10⁻¹⁶. Cùng RGB chuẩn CLIP, không biến đổi ảnh, không gradient. Bootstrap 5.000 mẫu seed 42, cân đều 25 lớp và giữ đích đo cố định. Hướng chênh ước lượng từ trung bình dùng số bản khác nhau, thông tin ở ảnh neo đã được loại nhưng nhiễu ước lượng còn tồn tại.

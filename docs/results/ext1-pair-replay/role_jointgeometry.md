# Vì sao kéo hai tâm miền lại gần vẫn có thể làm các lớp lệch nhau?

19/12/2026 · `research/shared-competition-readout` trên `4922e206` · Kaggle T4 · [Kế hoạch](role_jointgeometry-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_jointgeometry.py) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_jointgeometry_report.py) · [Bảng đầy đủ](role_jointgeometry.txt) · [Dữ liệu](role_jointgeometry.npz).

**Phát hiện chính trên Ext‑1.** So với R, cách đọc giữ phân phối riêng của các head và chia sẻ biến ưu tiên ở cùng vị trí làm khoảng cách bình phương giữa tâm hai miền giảm **27,41%**. Tuy vậy, khoảng cách bình phương trung bình giữa các cặp tâm lớp tương ứng tăng **0,00254 [0,00028, 0,00494]**. Dấu hai kết quả giữ nguyên trong cả 25 lần bỏ riêng từng lớp khỏi thống kê. Mọi ảnh gốc vẫn nằm trong gallery khi chấm.

## Phép đo

Mỗi lớp có trọng số bằng nhau. Trong lớp, lấy trung bình đều 100 nguồn, trong mỗi nguồn lấy trung bình đều từng sketch. Tâm photo lấy trên tất cả photo của lớp, bao gồm cả phần mở rộng và bản trùng. Đặt $d_c=Q_c-P_c$ là hiệu tâm lớp c. Khi đó

$$\mathbb{E}_c\|d_c\|^2=\|\mathbb{E}_c d_c\|^2+\mathbb{E}_c\|d_c-\mathbb{E}_c d_c\|^2.$$

Hạng đầu đo độ dịch chung của hai miền. Hạng sau đo sai khác riêng theo lớp còn lại khi bỏ độ dịch chung. Gọi A, B là trung bình bình phương chuẩn hai tập tâm lớp sau khi trừ tâm từng miền. C là trung bình tích vô hướng giữa hai tâm đã trừ trung bình của cùng lớp. Độ khớp hướng là $\rho=C/\sqrt{AB}$. Tất cả là thống kê sau suy luận. Không đưa tâm tập dữ liệu vào bộ mã hóa.

| Chỉ số | R | Chung vị trí | Độc lập |
|---|---:|---:|---:|
| Dịch chung, bình phương |0,04579|0,03324|0,03473|
| Sai khác riêng theo lớp, bình phương |0,19128|0,20636|0,21803|
| Tổng |0,23706|0,23960|0,25275|
| Độ khớp hướng ρ |0,66409|0,64961|0,62961|
| Tỷ phần phương sai giữa lớp ở sketch |0,28862|0,29599|0,30440|
| Tỷ phần phương sai giữa lớp ở photo |0,31441|0,32213|0,31523|
| C |0,18810|0,19058|0,18512|
| mAP |72,526|72,643|71,273|
| Thắng nguồn (%) |62,376|62,166|61,437|

### Thay đổi so với độc lập

Dùng chung một biến ưu tiên cho cùng địa chỉ thay vì độc lập giúp tăng ρ thêm **0,0200 [0,0164, 0,0239]** dù tỷ phần phương sai giữa lớp của sketch giảm. Với $G=\sqrt{AB}$, tách $\Delta C=\bar G\Delta\rho+\bar\rho\Delta G$, dấu gạch trên là trung bình hai điều kiện. Trong +0,005456 của C, thay hướng đóng góp +0,005874 [0,004634, 0,006644] và thay độ phân tán đóng góp −0,000418 [−0,001759, 0,001129]. Đây là phân rã của C, không phải phân rã nhân quả của AP.

AP tăng trên 10.549 sketch, đóng góp +1,710 điểm cho mAP toàn tập. AP giảm trên 3.630 sketch, đóng góp −0,340. Chênh ròng +1,370. [Giữ cùng thứ hạng attention](role_jointrank.md) cho mức tăng nhỏ hơn nhiều.

### Thay đổi so với R

Dịch chung đóng góp −0,01255 vào hiệu bình phương khoảng cách giữa tâm lớp, phần riêng đóng góp +0,01509. ρ giảm 0,01448 [0,01059, 0,01855]. Tỷ phần phương sai giữa lớp tăng riêng ở cả hai miền. Do đó độ tách lớp trong từng miền, độ khớp giữa hai miền và độ dịch chung có thể thay đổi theo các hướng khác nhau. AP tăng trên 7.522 sketch và giảm trên 6.657 sketch. Phần tăng +0,702 gần bị bù hết bởi phần giảm −0,585. Phân biệt nguồn còn giảm 0,210 điểm phần trăm. Xem [CI và tiêu chí loại](role_jointhead.md).

Trong lớp, hiệp phương sai chuẩn hóa giữa từng sketch và photo nguồn tăng 0,00097 [0,00029, 0,00167] so với R, dù xác suất thắng nguồn giảm. Trung bình hiệu điểm và tần suất hiệu điểm dương đo hai tính chất khác nhau. Khi thay sketch bằng trung bình các bản vẽ cùng nguồn chỉ để đo, hiệp phương sai chuẩn hóa là 0,09130 so với 0,04859 của từng sketch. Khoảng chênh này phụ thuộc trực tiếp vào cách chuẩn hóa và số bản vẽ. Không dùng phép trung bình đó trong truy hồi.

### Kiểm tra và giới hạn

Toàn bộ AP theo lớp khớp lần chạy trước. Sai số so trực tiếp với hiệp phương sai nguồn dưới 2,59 × 10⁻¹¹. Kiểm tra thêm 96 trường hợp tổng hợp. Khoảng 95% là percentile bootstrap ghép 25 lớp, 5.000 lần seed 42, gallery cố định. Khi lấy lại lớp có hoàn lại, bình phương độ dịch chung tăng theo kỳ vọng đúng bằng phần riêng chia 25. Vì vậy khoảng percentile của **tỷ số** hai độ dịch có thể lệch và không bao điểm ước lượng. Với tỷ lệ giảm 27,41%, dùng kiểm tra bỏ từng lớp cho khoảng dao động **26,36–28,13%**, không diễn giải thành CI. Thống kê tổng khoảng cách không gặp độ lệch đó. Chưa điều chỉnh cho toàn bộ lịch sử thử giả thuyết. Chưa kiểm chứng chuyển tập.

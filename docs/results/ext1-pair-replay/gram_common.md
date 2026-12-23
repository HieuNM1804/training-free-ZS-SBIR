# Gram cải thiện ở nhóm ảnh sai nào?

[Kế hoạch](gram_common-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/gram_common.py) · [Dữ liệu](gram_common.npz) · [Báo cáo chính](gram_common.txt) · [Tái lập](../../../experiments/ext1_pair_replay/gram_common_report.py) · [Chọn lại nhóm](gram_resample.txt) · [Mã bootstrap](../../../experiments/ext1_pair_replay/gram_resample_report.py)

Sketchy Ext‑1 phát triển, 14.179 sketch và 17.100 photo. Tesla T4, nhánh và commit theo kế hoạch. Sai số AP từng sketch tối đa 2,04 × 10⁻⁷. Với mỗi lớp truy vấn, xác định sáu lớp sai có chi phí trung bình cao nhất theo F ở 23 lớp truy vấn còn lại, loại cả lớp đang xét và lớp sai. Chỉ dùng nhóm trong phân tích sau khi xếp hạng. Số trong ngoặc là CI 95% khi chọn lại nhóm trong 5.000 bootstrap lớp seed 42, cố định gallery.

| So sánh | Tổng mAP | Sáu lớp | 18 lớp còn lại |
|---|---:|---:|---:|
| Fixed-prefix F sang Gram A |+2,024 [0,558, 3,514]|+2,278 [0,571, 3,270]|−0,253 [−1,092, 1,097]|
| F sang căn có dấu một vector g |+1,037 [0,430, 1,585]|+0,409 [0,081, 0,826]|+0,628 [0,139, 0,978]|
| g sang A |+0,988 [−0,222, 2,180]|+1,869 [0,182, 2,592]|−0,881 [−1,508, 0,444]|

Khi giữ nhóm cố định, CI của −0,881 là [−1,782, −0,087]. Sau khi chọn lại nhóm, không kết luận phần này giảm ổn định. Trung vị tỷ lệ giao với nhóm ban đầu là 80,15%. Chi phí AP từng lớp phụ thuộc vào thứ hạng do tất cả lớp tạo ra. Các giá trị không dự đoán kết quả nếu bỏ ảnh ra khỏi gallery.

Đối chứng ghép hai cặp đúng nguồn khác lớp, dùng tổng hai điểm để triệt tiêu dịch cộng theo hàng và cột. Gram giảm 0,075 điểm phần trăm [−0,103, −0,051] so với g, ở vùng gần trần 99,5%. Không có bằng chứng từ đối chứng này cho khả năng ghép tốt hơn. Hiệu ứng cũng có thể phụ thuộc thang điểm. Không ngoại suy sang phân biệt trong lớp.


## Khi không chia nhóm lớp

[Phân tích hậu nghiệm](../../../experiments/ext1_pair_replay/gram_overlap_report.py) · [Số liệu](gram_overlap.txt)

Với mỗi cặp trong 300 cặp lớp truy vấn khác nhau, chuẩn hóa chi phí AP của 23 lớp đối thủ chung thành phân phối riêng cho mỗi bên. Tích vô hướng hai phân phối là xác suất hai lần rút độc lập theo chi phí trùng lớp ảnh sai. Đây không phải tỷ lệ hai ảnh top 1 trùng lớp. Trung bình đều 300 cặp, lấy mẫu lại 25 lớp 5.000 lần seed 42, nhân hai số lần xuất hiện của hai lớp truy vấn để tạo trọng số cho mỗi cặp. Gallery giữ nguyên.

Xác suất trùng lớp theo chi phí là 5,932% cho F, 5,888% cho g và 5,462% cho A. A trừ g là −0,425 điểm phần trăm [−0,828, −0,079], bỏ lần lượt mỗi lớp truy vấn cho khoảng [−0,494, −0,345]. Chuẩn hóa thêm theo số ảnh mỗi lớp trước khi chuyển thành phân phối cho −0,410 [−0,790, −0,086]. Chênh g trừ F có CI chứa 0. Kết quả phù hợp với việc A làm lỗi ít tập trung vào cùng lớp đối thủ giữa các truy vấn. Hai hệ có thể phân bố lỗi khác nhau dù cùng mAP. Không coi đây là bằng chứng cải thiện quan hệ hình dạng hay nhận dạng instance.

CI của đối chứng ghép cặp trong phần trước chỉ lấy mẫu lại lớp truy vấn neo, giữ đối thủ cố định. Đối chứng [bốn nguồn](quartet.md) lấy mẫu lại cả hai lớp với phép chọn cặp khác. Không gán ý nghĩa xác nhận độc lập cho các CI này.

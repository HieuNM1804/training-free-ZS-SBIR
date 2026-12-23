# Vì sao cho từng photo chọn cách đọc sketch có thể làm xếp hạng kém đi?

[Kết quả cập nhật và kiểm tra tác động trái chiều trên sketch và photo](mechanism_summary.md)

Sketchy Ext‑1 phát triển, CLIP ViT‑B/32 đóng băng, 14.179 sketch và 17.100 photo. Giữ bản trùng. Kaggle T4, nhánh `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Các khoảng 95% lấy lại mẫu 25 lớp truy vấn 5.000 lần, seed 42, giữ gallery. Đây là kết quả thăm dò trên một split.

**Quyết định**. [MVP](ordinal_projection.md) đạt 68,68 mAP và 76,74 P@100. So F zero-data 69,16, chênh −0,48 [−1,29, 0,30]. Đối chứng giữ khối lượng đạt 69,95. Cả hai dưới 71,39. [Moment điều kiện](mass.md) vẫn cao nhất trong các thử nghiệm thuần ảnh ở đây với 71,63, nhưng CI so với mốc lịch sử 69,39 chứa 0. Chưa giữ được phương pháp mới.

## Ba kết quả cần phân biệt

1. [Chẩn đoán có nhãn](redraw_oracle.md) cho thấy 1.345 sketch khó vẫn có ô hữu ích. Biết vị trí ô bằng nhãn giúp lấy lại 3,68 điểm quy toàn tập. [Chỉ biết số ô và lấy theo attention](count_only.md) giúp 0,51 điểm. Không dùng các con số này để báo mAP hợp lệ.
2. [Cận hình học](common_ray.md) chứng minh có những cặp đảo bất chấp cách gộp các patch theo thứ tự attention. Tách khối lượng làm cận dưới của phần mất AP giảm từ 22,26 xuống 17,22. Đây là chênh lệch giữa hai cận. Chưa biết có một vector đơn lẻ nào sửa đồng thời các cặp đó.
3. [Thử nghiệm không nhãn](ordinal_projection.txt) cho phép mỗi photo chọn hướng trong nón của sketch. Nới nón làm biên đúng trừ sai giảm thêm 0,02097 [0,01742, 0,02464] và mAP giảm 1,27 [0,47, 2,20] so với giữ nguyên khối lượng. [Phân tích cặp](projection_pairs.txt) cho thấy độ tập trung attention và mức giảm cận có liên hệ trái dấu với AP. Không suy nguyên nhân từ tương quan này.

## Nút thắt quan sát được

[Ba loại lỗi và năm ca ảnh](pair_barrier.md) phân rã 30,84 điểm mất của F. Có 22,37 điểm với ít nhất một tiền tố thắng, 8,29 chỉ có patch riêng thắng và 0,18 không patch nào thắng. [Tối ưu đồng thời](single_ray.md) và [chi phí đảo cặp đúng](retained_pairs.md) cho thấy hướng tối đa AP theo nhãn hy sinh 1,63 điểm sửa cũ để giảm 28,59 điểm lỗi mới với patch. Không dùng oracle làm điểm phương pháp.

[Chuyển giữa bản vẽ](index_transfer.md), [góc với F](ray_angle.md) và [ghép hai điểm](matched_read.md) đều cho thấy khó chọn một hướng chung an toàn. Cần tìm tín hiệu ngay trong sketch dự báo được chi phí gây lỗi mới khi cố định mức sửa lỗi cũ. Chưa xác lập tính mới hay tổng quát hóa.
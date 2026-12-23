# Điểm tăng có trải đều trên các lớp không?

18/12/2026 · research/within-source-tradeoff · 4922e206 · CPU trên AP từng truy vấn đã lưu từ GPU. [Kế hoạch](role_robust-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_robust_report.py) · [Số liệu](role_robust.txt) · [RGB](role_rgb_api.md) · [Chuyển bộ đã khóa](../z-transfer/README.md)

Ext‑1 là tập phát triển. Giữ nguyên 14.179 sketch và 17.100 photo cùng toàn bộ thứ hạng. CI95 bootstrap ghép theo 25 lớp, 5.000 lượt, seed 42, chưa hiệu chỉnh cho chọn mô hình. Ba lớp được xác định riêng cho từng cặp theo tổng đóng góp dương vào mAP. Cột cuối mô phỏng thay đổi tỷ trọng lớp trong trung bình truy vấn, không loại bất cứ ảnh nào khỏi truy hồi.

| So sánh | Δ mAP [CI95] | Trung vị Δ lớp | Lớp tăng | Ba lớp lớn nhất trong phần tăng dương | Δ còn lại trên 22 lớp |
|---|---:|---:|---:|---:|---:|
| z so B1 |+9,211 [5,612, 13,245]|+5,949|22|33,6%|+6,782|
| z so B1 × W₀ |+3,346 [0,616, 6,883]|+0,066|13|75,1%|+0,584|
| z so h |+3,420 [1,699, 5,299]|+1,785|18|38,3%|+2,221|
| h so B1 × W₀ |−0,074 [−2,616, 2,774]|−0,826|11|57,1%|−1,795|
| R so fixed-prefix zero-data |+3,367 [2,334, 4,369]|+3,431|22|26,2%|+2,814|
| R so CC |+0,485 [0,127, 0,846]|+0,487|19|39,5%|+0,269|

[h](refine_audit.md) có cùng hướng và từ vựng với z. Trên từng truy vấn, chỉ hệ số độ dài phía photo có thể đổi thứ hạng giữa h và z. Hiệu này có độ phủ tốt hơn hiệu tổng so với B1 × W₀. Thay đầu đọc cũ bằng h có trung bình gần 0 nhưng biến động lớn theo lớp. Không thể quy riêng cho kích thước từ vựng vì nhiều yếu tố đổi cùng lúc. [R](radial.md) đạt 72,526 so với 69,159 zero-data. Đối chứng CC 72,041 cho thấy riêng tác dụng đổi bậc moment nhỏ. Mốc 69,389 có dùng ảnh seen.

## Phân bố lớp và tài nguyên văn bản

Với toàn bộ 53.130 cách lấy năm lớp truy vấn có trọng số bằng nhau, gallery vẫn đầy đủ, z hơn tích ít nhất 1,5 điểm ở 57,15% nhóm và không tăng ở 12,75%. R hơn fixed-prefix zero-data ít nhất 2 điểm ở 47.563/53.130 nhóm (89,52%). Tỷ lệ R không tăng là 8/53.130. Các nhóm có giao nhau, không phải 53.130 thử nghiệm độc lập. Nếu cho mỗi lớp trọng số tối đa 2/25, mức tăng thấp nhất của z so tích là −0,804, của R so fixed-prefix là +1,176. Đây là cận chính xác khi đổi tỷ trọng lớp vì dồn tối đa vào 12 lớp tăng ít nhất và 1/25 còn lại vào lớp thứ 13 là tối ưu. Cận không xét thay đổi ảnh, ngữ nghĩa hoặc gallery.

Với U dùng chung 33.121 mục từ nhưng phân bố đều, z hơn U 2,824, trung vị 2,601, tăng 18/25 lớp. U hơn tích 0,522 nhưng chỉ tăng 6 lớp, trung vị −1,912. Độ lệch chuẩn qua lớp của U trừ tích là 11,98 điểm, giảm còn 8,32 điểm với z trừ tích. So sánh U với tích thay đổi cả bộ từ và quy tắc tính điểm nên chưa xác định riêng tác động của từ vựng. [Hai độ sâu đánh giá](role_depth.md) cho biết phép thay đổi có còn tác dụng ở mAP@200.

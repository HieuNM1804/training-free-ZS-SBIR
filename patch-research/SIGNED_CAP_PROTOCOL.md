# Giữ đồng thời bằng chứng từ các hướng patch

[12 patch gần FP](AXIS_BALANCE_RESULTS.md) có tín hiệu chọn phía. Giữ góc từng patch với FP, phản chiếu phần vuông góc để hướng về G của [kiểm tra dấu](PATCH_AXIS_PROTOCOL.md). Tìm vector đơn vị có cosine nhỏ nhất với 12 vector đó lớn nhất có thể. Dùng [điểm chuẩn nhỏ nhất trong bao lồi, CVPR](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shanu_Min_Norm_Point_CVPR_2016_paper.pdf), chuẩn hóa rồi so photo FP.

So FP, P376, giữ phía gốc, đảo phía G, tráo dấu seed 42, trung bình đều và G trực tiếp. G dùng text CLIP từ Q. Báo cả chênh với P376. Dừng nếu không +5 so FP trên hai split hoặc không hơn đối chứng. [Điều kiện](GOAL.md).

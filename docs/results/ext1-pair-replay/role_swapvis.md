# Cùng một cặp ảnh khi đổi bản vẽ

Ext‑1 phát triển, hai Tesla T4, `research/leave-out-word-hubs` trên `4922e206`. [Thiết kế](role_swapvis-plan.md) · [Đếm toàn bộ bảy cách đọc](role_seven.md) · [Đối chứng ba đầu đọc](role_persistnull.md) · [GPU](../../../experiments/ext1_pair_replay/role_bswapvis.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_swapvis_report.py) · [Kết quả](role_swapvis.txt).

Chọn cặp ảnh đúng và sai mà B1, W₀ và Z đều xếp sai trước lẫn sau MLP cuối phía photo. Giữ hai ảnh cố định và kiểm tra thứ tự pure visual zero-data 69,159. Trọng số là chi phí mất AP theo hạng ảnh đúng tại B1 hoặc Z. Tất cả các truy vấn chấm độc lập trên 17.100 ảnh kể cả trùng. Chỉ sau khi chấm mới dùng thông tin nguồn. Một truy vấn không có bản vẽ khác cùng nguồn nên phép so sánh còn 14.178. Lấy 2.048 cặp có hoàn lại mỗi sketch theo chi phí lỗi của baseline, seed 42. Sai số từng nửa mẫu so với chi phí đếm chính xác dưới 0,005 điểm AP cho ba đại lượng kiểm tra.

| Truy vấn pure visual | Tỷ lệ lặp lỗi theo B1 | Theo Z | Vượt mức nền B1 | Vượt mức nền Z |
|---|---:|---:|---:|---:|
| Bản vẽ ban đầu |73,12%|72,45%|16,59|14,16|
| Bản vẽ khác cùng nguồn |31,06%|29,96%|6,49|5,21|
| Bản vẽ cùng lớp khác nguồn |20,27%|19,70%|4,44|3,29|

Mức nền lấy trên tất cả cặp sai của baseline ở truy vấn ban đầu và tính riêng cho mỗi cách đổi truy vấn. Chênh lệch sau hiệu chỉnh khi đổi bản vẽ cùng nguồn ở Z là 8,95 điểm phần trăm [7,89, 9,94]. Đổi tiếp sang nguồn khác cùng lớp giảm thêm 1,92 [1,36, 2,60]. Hai mức ở B1 là 10,10 và 2,05. Hiệu hai mức dương ở 25/25 lớp của cả hai hệ. CI95 ghép theo 25 lớp, 5.000 lượt seed 42. Cân đều theo nguồn, Z lần lượt đạt 71,27%, 30,05%, 19,87%. Cân đều theo lớp đạt 71,53%, 29,98%, 19,76%.

Việc chọn cặp theo bản vẽ ban đầu làm tỷ lệ thô dễ cao. Các đầu đọc cùng dùng CLIP. Không thể suy ra rằng nét vẽ thiếu, đặc điểm người vẽ hoặc một head cụ thể là nguyên nhân. Không cộng tỷ lệ này với mAP và không dùng nhiều sketch trong phương pháp.

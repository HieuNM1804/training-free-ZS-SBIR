# Lỗi nào lặp lại khi thay bản vẽ?

Ext‑1 phát triển, `research/leave-out-word-hubs` trên `4922e206`, hai T4. [Thiết kế](role_querygap-plan.md) · [Thống kê](role_querygap.txt) · [Đối chứng chéo](role_crossquery-plan.md) · [Bảng chéo](role_crossquery.txt) · [Mã](../../../experiments/ext1_pair_replay/role_bcrossquery.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_crossquery_report.py). Giữ nguyên gallery 17.100 ảnh và đầu đọc photo cuối cùng. Thay trạng thái CLS của sketch trước chiếu qua ln_post và visual.proj. 14.179 sketch cho mAP, 14.178 có bản vẽ khác cùng nguồn. Mỗi truy vấn được chấm độc lập. Đối chiếu sau chấm lấy 2.048 cặp theo chi phí AP mỗi truy vấn, seed 42. Các ô khi thời điểm đọc giống nhau khớp từng truy vấn ở hai thí nghiệm. Bootstrap ghép 5.000 lượt theo 25 lớp.

| Tầng đọc sketch | B1 mAP | Z mAP | Cùng nguồn lặp lỗi Z | Khác nguồn cùng lớp lặp lỗi Z |
|---|---:|---:|---:|---:|
| Trước attention cuối |26,82|11,77|83,50%|81,48%|
| Sau attention |66,46|71,88|34,86%|25,12%|
| Sau MLP |68,80|75,10|31,14%|21,84%|

Mỗi hàng trên chọn lại cặp sai. Khi cố định cặp theo lỗi Z cuối cùng, phần lặp ở bản vẽ cùng nguồn qua ba thời điểm lần lượt là 39,29%, 32,34%, 31,14%. Với bản vẽ cùng lớp khác nguồn là 37,22%, 23,15%, 21,84%. Như vậy attention cuối giảm lỗi lặp ở cả hai, mạnh hơn ở khác nguồn. Chênh lệch mức giảm quy theo chi phí AP là 1,77 [1,18, 2,44] điểm, cùng dấu 25/25 lớp. B1 tương ứng 1,31 [0,86, 1,86]. Trên cùng cặp, phần tăng chênh lệch qua MLP có khoảng chứa 0 cho cả hai hệ. Không diễn giải thành tăng mAP mới. Các tầng sớm dùng phép chiếu của tầng cuối nên kết quả không đo trực tiếp lượng thông tin còn trong CLS. [Đối chứng pure visual](role_swapvis.md).

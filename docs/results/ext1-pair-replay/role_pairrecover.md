# Tín hiệu phân biệt nguồn khi hai sketch cùng thích một ảnh

19/12/2026 · Phát triển Ext‑1 · `research/conditional-pair-recovery`, `4922e206` · ViT‑B/32, Kaggle T4. [Thiết kế](role_pairrecover-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_pairrecover.py) · [Đối chiếu](../../../experiments/ext1_pair_replay/role_pairrecover_report.py) · [Kết quả](role_pairrecover.txt).

Mỗi cặp nguồn đóng góp như nhau. Dùng từng sketch riêng lẻ và kiểm tra tất cả các tổ hợp sau suy luận. Gọi u và v là chênh giữa điểm ảnh của mình và ảnh bên kia, riêng cho mỗi sketch. Nếu uv < 0 thì cả hai cùng thích một ảnh, điểm thắng riêng lẻ trung bình đúng bằng 50%. Khi u+v > 0 vẫn có thể ghép đúng cả cặp. Hòa tính nửa. Bảng dưới ghi xác suất ghép đúng theo %.

| Tập cặp trong lớp | Tỷ trọng | R | Fixed | CLS | z | log z |
|---|---:|---:|---:|---:|---:|---:|
| Tất cả |100|71,825|71,136|71,319|58,701|61,919|
| Cùng chọn theo z |78,287|69,865|69,018|69,371|54,827|58,938|
| Cùng chọn theo R |63,523|64,875|64,517|66,448|55,161|57,570|
| Cùng chọn theo từng cách R, CLS, z |46,970|63,803|63,125|64,946|53,378|56,168|

Ở hàng cuối, 95% CI ghép 25 lớp là [62,047, 65,682] cho R và [63,193, 66,619] cho CLS. Photo được ưu tiên có thể khác giữa các phương pháp. Khi so khác lớp, hàng cuối chỉ chiếm 2,053%, R ghép đúng 92,526%. Đổi z sang log z bảo toàn thứ hạng riêng nhưng đổi phép ghép. Đây là chẩn đoán phụ thuộc thang đo, chưa cho biết số điểm mAP có thể sửa. Không đưa sketch thứ hai vào truy hồi.

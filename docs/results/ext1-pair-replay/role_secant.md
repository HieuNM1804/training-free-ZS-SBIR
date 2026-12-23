# Bảo toàn tổng đóng góp qua MLP có giúp pure visual?

18/12/2026 · `research/patch-mlp-secant` · e04f01ef · Kaggle Tesla T4 · [Kế hoạch](role_secant-plan.md) · [Mã GPU](../../../experiments/ext1_pair_replay/role_secant.py) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/role_secant_report.py) · [Bảng đầy đủ](role_secant.txt) · [Kết quả](role_secant.npz)

**Loại phương pháp.** Chỉ Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo. Ảnh RGB theo quy trình benchmark, không đổi màu, không trích biên, không tạo ảnh phụ. Giữ mọi bản trùng. Dùng CLIP ViT‑B/32 đóng băng, cùng 49 patch, một lần trích xuất mỗi ảnh, cùng moment và cosine. Tái dùng tensor đã [đối chiếu từ RGB](role_rgb_patch.txt). Không dùng từ, nhãn, thống kê gallery hay ảnh khác để trích đặc trưng.

| Cách đọc patch | mAP | P@100 | Thắng ảnh nguồn khác cùng lớp (%) |
|---|---:|---:|---:|
| R trước MLP |72,526|78,078|62,376|
| Phân bổ tại điểm cuối |67,706|75,139|61,373|
| Phân bổ sai phân hữu hạn |71,405|77,748|61,963|

Sai số tối đa khi cộng về thay đổi đầu ra khối giảm từ 1,590 xuống 4,06 × 10⁻¹⁵ hoặc thấp hơn. Phép sai phân hơn đối chứng tại điểm +3,700 mAP [2,450, 5,064], nhưng thua R −1,120 [−2,190, −0,046], chỉ thắng 6/25 lớp. So với CR, chênh −1,202 [−2,309, −0,086]. Khả năng phân biệt nguồn giảm 0,413 điểm phần trăm so với R. CI95 bootstrap ghép lớp 5.000 lượt seed 42. R khớp ba chỉ số theo từng lớp.

Bảo toàn tổng vector chỉ kiểm soát moment bậc một của các vector gốc. Phép đọc R lấy tổng các tích ngoài đã chia độ dài. Hai thông điệp đối nhau triệt tiêu ở tổng, nhưng cộng dồn trong R. Do đó sai số tổng bằng 0 vẫn cho phép thay đổi lớn sau khi gộp. Thí nghiệm bác bỏ việc chuyển thẳng cải thiện từ [đầu đọc z](role_crossangle.md) sang R. Chưa quy được lỗi riêng cho MLP vì đường fixed prefix và phép gộp cùng khác z. Không chỉnh tham số để cứu phương pháp.

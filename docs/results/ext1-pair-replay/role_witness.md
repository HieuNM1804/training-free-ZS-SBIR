# Các từ lân cận nhất quán giữa hai prompt có giúp truy hồi?

22/12/2026 · `research/context-neighbor-witness` trên `4922e206` · Ext‑1 phát triển · [Thiết kế](role_witness-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bwitness.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nwitness.py) · [CPU](../../../experiments/ext1_pair_replay/role_witness_report.py) · [Bảng](role_witness.txt) · [B1 và W₀](role_bwitness.npz) · [Z](role_nwitness.npz)

Loại MVP. Phân bố láng giềng được tính riêng trong hai mẫu câu, mỗi lần có đúng một bộ từ. Loại chính tên đó khỏi cả hai phân bố. Điều kiện hóa phân bố tên của một ảnh theo biến cố hai từ lân cận độc lập trùng nhau. Điều này ưu tiên các tên có nhóm lân cận nhỏ và ổn định qua ngữ cảnh. Kiểm tra cả phiên bản bỏ điều kiện trùng danh tính, chỉ giữ tích hai chuẩn L2. CLIP ViT‑B/32, không học, không ảnh seen hay tăng cường. Giữ 14.179 sketch và 17.100 photo gồm các bản trùng.

| Hệ | Gốc | MVP | Chỉ độ tập trung | Hoán vị | Δ so với gốc [CI95%] |
|---|---:|---:|---:|---:|---:|
| B1 | 68,803 | 67,164 | 67,748 | 68,544 | −1,639 [−4,388, +0,871] |
| W₀ | 74,587 | 71,430 | 72,278 | 72,890 | −3,158 [−5,781, −0,699] |
| Z | 75,101 | 69,791 | 70,739 | 60,512 | −5,310 [−10,780, −0,405] |

Trên Z, MVP cao hơn một hoán vị cố định 9,279 điểm nhưng kém đối chứng độ tập trung 0,947 điểm [−1,647, −0,393]. Việc tên cạnh nhau giống nhau giữa hai miền chưa chứng minh chúng có ích cho xếp hạng ảnh. Tác động lớn lên phân bố, với tổng biến phân trung bình 0,720 cho sketch và 0,695 cho photo của Z. Không suy ra mọi dạng quan hệ ngữ nghĩa đều vô ích. Bootstrap ghép trên 25 lớp với 5.000 mẫu seed 42, không đo biến thiên giữa các hoán vị. Không chạy thêm hệ số.

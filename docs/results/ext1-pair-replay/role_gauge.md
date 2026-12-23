# Vì sao chưa thể quy nguyên nhân cho riêng γ của CLIP

23/12/2026 · `research/affine-invariance` trên `4922e206` · Ext‑1 phát triển, 2 Tesla T4 · [Thiết kế và nguồn](role_gauge-plan.md) · [601](../../../experiments/ext1_pair_replay/role_bgauge.py) · [32.875](../../../experiments/ext1_pair_replay/role_ngauge.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_gauge_report.py) · [Số liệu](role_gauge.txt) · [GPU 0](role_bgauge.npz) · [GPU 1](role_ngauge.npz)

Với c là CLS chuẩn hóa, đầu ra trước chuẩn hóa độ dài bằng cK+b, K=diag(γ)P và b=βP. Nhân γ và β theo từng kênh với d khác 0 rồi chia các hàng tương ứng của P cho d vẫn giữ nguyên K và b. Trên toàn bộ 31.279 ảnh, sai số lớn nhất trước chuẩn hóa là 5,33×10⁻¹⁵. Chọn d=1/γ khiến thay γ mới bằng 1 chỉ còn sai số 7,11×10⁻¹⁵. Với d=γ sai khác cực đại khi bỏ γ mới là 1,736. Hai kiểm tra dùng fp64 trên cùng CLS lưu. Thử nghiệm tăng điểm của [checkpoint gốc](role_gentropy.md) vẫn đúng. Không thể suy từ đó rằng γ tự nó định danh trục nhiễu miền.

Đồng biến hạng của 1/γ và độ nhất quán đáp ứng hai prompt ở từng kênh K rất yếu. Với 601 tên ρ=0,0625 và p=0,0364. Với 32.875 từ ρ=0,0098 và p=0,3849. Không qua điều kiện đồng thời. Loại đề xuất cân kênh theo thống kê này. Đây là đối chứng về định danh tham số và về prompt, chưa đo trực tiếp độ lệch hai miền ảnh qua thống kê đó.

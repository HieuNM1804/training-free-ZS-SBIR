# Thay phép chiếu ảnh bằng thừa số trực giao khi dùng text

22/12/2026 · `research/polar-text-transfer` từ `4922e206` · hai Tesla T4 · Sketchy Ext‑1 phát triển. [Đăng ký](role_polar-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bpolar.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_npolar.py) · [CPU](../../../experiments/ext1_pair_replay/role_polar_report.py) · [Bảng](role_polar.txt) · [B1, W₀](role_bpolar.npz) · [Z](role_npolar.npz)

[Đối chứng thị giác](role_project.md) cho thấy cosine tăng sau khi bỏ co giãn trong phép chiếu. Với P = UΣVᵀ, lấy đầu ra ảnh nhân VΣ⁻¹Vᵀ rồi chuẩn hóa. Tính ngược bằng FP64, sai lệch ma trận so với UVᵀ dưới 8 × 10⁻¹⁴. Hai từ điển chạy riêng, tên và prompt gốc giữ nguyên. Không chọn tham số theo điểm.

| Hệ | Gốc | Cả hai | Chỉ sketch | Chỉ photo | Giữ hạng gốc |
|---|---:|---:|---:|---:|---:|
| B1 |68,803|68,723|69,360|68,297|68,420|
| W₀ |74,587|67,998|71,893|73,401|72,720|
| Z |75,101|66,899|72,387|73,770|74,575|

Giữ hạng gốc gán dãy giá trị sau can thiệp cho thứ tự tên cũ ở cả hai miền với W₀, Z. B1 chỉ làm ở sketch và dùng photo gốc, nên so với cột chỉ sketch. Với Z, khi dãy giá trị đã thay, đổi danh tính theo hạng mất 7,675 [4,988,10,636] mAP. Tương tác giữa hai phía −4,157 [−5,317,−3,100]. Với W₀ hai lượng là −4,722 và −2,708. Đây là hiệu ứng có điều kiện, chưa xác định phần riêng của thay đổi thứ tự khi giữ dãy giá trị gốc. Không chuyển lợi ích từ cosine sang hai đầu đọc text. Loại MVP.

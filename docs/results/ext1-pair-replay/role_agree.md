# Cận tăng AP khi chỉ sửa những photo trùng tên đầu với sketch

22/12/2026 · `research/leading-name-ap-ceiling` tại `4922e206` · Sketchy Ext‑1 phát triển · [Thiết kế](role_agree-plan.md) · [GPU 0](../../../experiments/ext1_pair_replay/role_bagree.py) · [GPU 1](../../../experiments/ext1_pair_replay/role_nagree.py) · [Tái lập](../../../experiments/ext1_pair_replay/role_agree_report.py) · [Bảng](role_agree.txt) · [B1 và W₀](role_bagree.npz) · [Z](role_nagree.npz)

Với mỗi sketch, M gồm các photo có tên đầu giống tên đầu của sketch. Dùng đầu đọc gốc của từng hệ. B1 dùng cực đại đáp ứng có dấu bên photo. Đếm phần mất AP có cả ảnh đúng và ảnh sai ngoài M. Cho phép biết nhãn để tìm giới hạn khi giữ nguyên thứ tự tương đối ngoài M. Do mỗi lần đổi ảnh đúng lên trước một ảnh sai đều tăng AP, đưa mọi ảnh đúng trong M lên đầu và mọi ảnh sai trong M xuống cuối đạt cận. Nếu chỉ đổi chỗ bên trong M, xếp ảnh đúng trước ảnh sai tại các vị trí của M. Không dùng nhãn trong suy luận.

| Hệ | Ảnh đúng thuộc M, trung bình theo sketch | Tỷ trọng mất AP ngoài M | Δ tối đa trong M | Δ tối đa di chuyển tự do M |
|---|---:|---:|---:|---:|
| B1 | 30,96% | 93,87% | +0,188 | +1,610 |
| W₀ | 34,48% | 93,54% | +0,184 | +1,203 |
| Z | 12,42% | 98,94% | +0,021 | +0,186 |

Cả ba đều dưới ngưỡng trên tập phát triển. Với W₀, CI95% của cận tự do [0,761, 1,741] còn cắt ngưỡng. W₀ tái lập tỷ trọng cũ. 21 lần dựng lại danh sách khớp công thức và mọi AP gốc sai lệch dưới 2 × 10⁻⁷. Không suy ra tên đầu ít quan trọng, vì chính tên này có thể góp phần lớn điểm dù ở hạng thấp hơn bên kia. Cận không áp dụng khi thay đổi thứ tự giữa hai photo ngoài M.

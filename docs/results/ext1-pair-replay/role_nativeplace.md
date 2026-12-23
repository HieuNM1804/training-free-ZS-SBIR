# Vai trò của bản đồ vị trí chung ở lần CLS đọc cuối

22/12/2026 · [Đăng ký](role_nativeplace-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bplace.py) · [Z](../../../experiments/ext1_pair_replay/role_nplacechunk.py) · [Tái lập](../../../experiments/ext1_pair_replay/role_nativeplace_report.py) · [Bảng đầy đủ](role_nativeplace.txt).

Sketchy Ext‑1 phát triển. B1 một từ điển 601 tên. Z một từ điển 32.875 token. Giữ 14.179 sketch và 17.100 photo. A gốc, C bảo toàn khối lượng mỗi head và mỗi vị trí nhưng xóa phụ thuộc giữa head và vị trí, U phân đều trên 49 patch trong từng head. Giữ self và MLP. Thay một phía mỗi lần. Báo mAP@all. Cột chênh kèm CI95 ghép 25 lớp 5.000 lần seed 42.

| Hệ | Phía | A | C | U | C−U | A−C |
|---|---|---:|---:|---:|---:|---:|
| B1 | Sketch | 68,803 | 67,809 | 58,898 | 8,911 [6,083, 12,302] | 0,993 [0,313, 1,791] |
| B1 | Photo | 68,803 | 68,516 | 64,879 | 3,637 [2,585, 4,879] | 0,287 [−0,311, 0,857] |
| Z | Sketch | 75,101 | 74,009 | 65,186 | 8,823 [6,146, 11,932] | 1,092 [0,398, 1,885] |
| Z | Photo | 75,101 | 74,739 | 69,474 | 5,265 [3,807, 6,997] | 0,362 [−0,139, 0,852] |

Giả thuyết photo phụ thuộc mạnh hơn bị bác bỏ. C−U ở sketch trừ photo đạt 5,275 [2,824, 8,220] cho B1 và 3,558 [1,080, 6,201] cho Z, cùng dấu ở @200. Cosine sau U so với A ở sketch cao hơn photo (0,972 và 0,959) dù mAP giảm nhiều hơn. Tác động phụ thuộc hướng thay đổi, vai trò truy vấn và cách tính AP. Không suy ra lỗi nền hay mức gain có thể đạt. Phân rã U→C→A giữ một thứ tự can thiệp.

Lần đầu Z vượt bộ nhớ khi đọc từ. Lượt chạy lại trên GPU 1 đọc 512 ảnh mỗi lần với đủ từ. Cả hai hệ tái lập chính xác mAP@all và P@100 từng truy vấn ở A. Sai số dựng lại CLS dưới 4×10⁻⁶. Xem [B1](role_bplace.npz) và [Z](role_nplacechunk.npz).

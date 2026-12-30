# P1064 · Có nên sửa phân bố vùng phủ ở cả hai phía?

**Loại.** Thêm cửa sổ làm CLIP đọc được bằng chứng vượt qua nội suy, nhưng không cải thiện so với lưới 49 patch gốc. Hai split phục vụ phát triển. Chạy trên Kaggle qua `research.ipynb`, mỗi split lấy 12 sketch mỗi lớp, toàn gallery. Giữ nguyên ảnh và số bản trùng.

| Cấu hình | Ext-1 @all | Ext-2 @200 |
|---|---:|---:|
| FP | 69,629 | 67,800 |
| QprojSR | 71,245 | 69,161 |
| Cùng pha, đều | 68,579 | 66,517 |
| Vùng phủ cả hai | 68,621 | 66,138 |
| Chỉ sketch | 68,029 | 66,690 |
| Chỉ photo | 70,252 | 67,513 |
| Nội suy | 62,870 | 61,992 |
| Tráo vùng phủ | 68,226 | 65,945 |

Vùng phủ so với đều tăng 0,042 [−0,295, 0,399] và giảm 0,378 [−0,749, −0,017]. Chênh lệch với QprojSR là −2,624 và −3,022. Bootstrap ghép lớp 10.000 lần. Cả 25 hàng đối chứng đã khớp từng metric V114. Kiểm tra đảo thứ tự làm hai vị trí ngoài top 200 thay đổi ở PhaseBoth trong một lần trên 512 photo, sai khác score bằng 0 và sai khác bốn metric bằng 0. Xem [chi tiết](rank_audit.csv). Giữ nguyên topk gốc.

P260 và SeeFine là tiền lệ cho lưới cùng pha. V058 là tiền lệ cho vùng phủ. Không nhận novelty cho các thành phần đó. Chi tiết ở [kế hoạch](plan.md). Chạy `python report.py ph1064a` với V114/full1 và V125/pilot1 trong `../../visual-2` rồi `python rank_check.py`.

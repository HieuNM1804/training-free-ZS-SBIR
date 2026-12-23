# Đối thủ của hai đầu đọc khi cùng quan sát một bản vẽ

22/12/2026 · `research/redraw-error-identity` · nền `4922e206` · T4 × 2 · [Thiết kế](role_idloss-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bidloss.py) · [So sánh](../../../experiments/ext1_pair_replay/role_idloss_report.py) · [Kết quả](role_idloss.txt)

14.179 sketch và 17.100 photo nguyên vẹn trên Ext‑1. Với hai phân bố tổn thất P và Q, đo 100 Σ√(PᵢQᵢ). Tổng căn tích càng lớn, hai hệ càng mất AP vào cùng những ảnh. Cân đều nguồn, ghép hai chiều trong mỗi cặp. Cùng sketch trừ hai sketch khác nhau của một nguồn, đơn vị điểm độ trùng.

| B1 so với N | Ảnh đúng | Ảnh sai | Lớp sai | Ảnh sai trừ ảnh đúng [CI95] |
|---|---:|---:|---:|---:|
| 35.852 cặp | 9,94 | 15,19 | 11,14 | 5,25 [2,77, 8,01] |
| Cặp gần AP nhất từng nguồn | 1,06 | 6,13 | 4,54 | 5,07 [3,64, 6,64] |
| Hai lần vẽ giữ từ đầu trong từng hệ | 2,38 | 4,90 | 3,60 | 2,52 [1,46, 3,65] |

B1/W₀ và W₀/N cùng dấu với 5,65 và 6,50 trên cặp gần AP nhất. Tất cả 25 lớp dương ở đối chứng này cho cả ba so sánh. Chỉ một nguồn có một bản vẽ, vẫn được chấm. Phần chênh trùng tuyệt đối chịu ảnh hưởng của số ảnh trong từng miền. Không suy ra lượng AP khả dụng, không kết luận nhân quả. Ba baseline so với lượt [cùng cỡ batch](role_bcycleword.npz) sai khác tối đa 1,95 × 10⁻⁷. W₀ khác bản nhân ma trận toàn bộ ở 95 sketch vượt 10⁻⁶, tối đa 4,66 × 10⁻⁵. Không thay đổi mAP tới ba chữ số thập phân.

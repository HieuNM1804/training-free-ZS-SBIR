# Kiểm tra bỏ phiếu trên cùng hai từ

22/12/2026 · Ext‑1 phát triển · [Kế hoạch](role_votecontrol-plan.md) · [MVP](role_orderatt.md) · [Bảng](role_votecontrol.txt) · [Phân tích](../../../experiments/ext1_pair_replay/role_votecontrol_report.py)

**Loại hướng đổi thứ tự bằng phiếu của bốn khối attention cuối.** Trong phép thử 32.875 từ, cả chọn theo đa số lẫn chọn theo tổng hạng vẫn có ích khi cung cấp cặp ứng viên dựa trên thông tin cùng nguồn. Cả hai mất lợi ích khi chọn giữa hai từ đầu của chính sketch. Thay đổi quy tắc gộp phiếu không giải thích hết thất bại của MVP.

| Hai ứng viên | B1 đa số | B1 tổng hạng | N đa số | N tổng hạng |
|---|---:|---:|---:|---:|
| Cùng nguồn và đối chứng khớp xác suất | +0,382 | +0,080 | +0,947 | +0,821 |
| Hai từ đầu của chính sketch trên cùng nhóm nhận | −0,018 | −0,107 | −0,008 | −0,020 |
| Hai từ đầu, toàn bộ 14.178 sketch có bản vẽ cùng nguồn | −0,721 | −1,745 | −0,104 | −0,253 |

Đơn vị là điểm AP chênh so với chọn bằng logit giữa cùng hai hành động. Hai hàng đầu tính trung bình cặp khi chỉ một sketch thay đổi, giữ 14.632 cặp của B1 và 21.496 cặp của N. Hàng cuối mỗi sketch chỉ xuất hiện một lần, 2.499 nguồn. Cả ba hàng cân đều nguồn. Không so trị tuyệt đối hàng cuối với hai hàng đầu hay với mAP chính thức. Phiếu đa số hòa tính kỳ vọng đều, tổng hạng hòa theo logit. Với N, CI 95% của tổng hạng lần lượt là [0,464, 1,304], [−0,050, 0,002] và [−0,538, −0,037]. Bootstrap 25 cụm lớp 5.000 lần, seed 42. Thay cặp từ cũng đổi độ lớn và loại hành động. Chưa thể tách riêng ảnh hưởng của việc biết nguồn. Không đưa thông tin nguồn vào truy vấn.

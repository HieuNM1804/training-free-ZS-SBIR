# Độ nhạy của tên với phép chiếu ảnh

23/12/2026 · Ext‑1 phát triển · `research/visual-response-variance` từ `4922e206` · 2 Kaggle T4. [Thiết kế](role_visvar-plan.md) · [Trích xuất](../../../experiments/ext1_pair_replay/role_bvisvar.py) · [Đối chứng CPU](../../../experiments/ext1_pair_replay/role_visvar_report.py) · [Bảng](role_visvar.txt).

**Loại giả thuyết độ nhạy tổng.** Gọi w là vector của một tên đã trừ tâm từ điển và L là ánh xạ ViT từ trước gain LayerNorm ra không gian CLIP, với phép trừ trung bình kênh ở đầu vào. Đặt v = ‖Lw‖ và r = ‖w‖. Độ phân tán tương đối của v là 2,10% trên B1 và 22,00% trên Z. Tương quan giữa v và r lần lượt 0,549 và 0,991. Số liệu tính riêng trên 601 tên và 32.875 từ. Không dùng ảnh seen, không điều chỉnh hiệu chuẩn.

Thống kê là chênh AP khi xóa tên so với hai tên kề nội suy theo logit, nhân dấu dự báo tên nhạy hơn ít có ích hơn, trung bình hạng 2–32. Trên 14.179 truy vấn, v có giá trị +0,052 [−0,019, 0,121] ở B1 và −0,201 [−0,344, −0,077] ở Z. Hậu nghiệm chỉ giữ v/r thu được +0,034 [−0,037, 0,110] và +0,246 [0,125, 0,390]. Dấu đúng 48,90% ở Z. Đây là chẩn đoán có trọng số, không phải mức tăng mAP.

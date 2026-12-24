# P110 · Bỏ cùng một thành phần cho sketch và photo tác động trái dấu

**Loại chiếu hai phía.** P109 cho thấy CLS làm tăng tác hại khi dùng chính CLS chọn patch. Đổi dấu hoặc quay CLS mà giữ Gram còn gây tương tác lớn hơn. Chỉ bỏ phần song song CLS ở sketch có lợi, chưa xác định phần chung của trọng số hay phần thay đổi từng ảnh. [P111](../P111/plan.md) kiểm tra hai khả năng ở cùng độ lệch góc.

| Cách đọc | mAP toàn bảng / @200 | Δ so FP [CI95] | Cặp sửa / hỏng theo KD | Đúng vào / ra 200 |
|---|---:|---:|---:|---:|
| CLIP | 30,161 / 42,341 | | | |
| FP | 69,159 / 77,421 | mốc mạnh | | |
| Qproj | 70,186 / 78,325 | +1,027 [0,452 · 1,668] | 1.033.721.784 / 719.030.345 | 153.069 / 125.305 |
| Pproj | 68,268 / 76,658 | −0,891 [−1,646 · −0,197] | 742.948.329 / 1.057.289.310 | 181.748 / 203.466 |
| Proj | 68,982 / 77,430 | −0,177 [−0,746 · 0,405] | 931.174.025 / 1.086.527.423 | 173.189 / 173.122 |

FP đọc 49 patch sau block 11 với query CLS đầu qua trọng số attention block 12. Trừ trung bình kênh của thông điệp không bias, nhân gamma cuối rồi chiếu, chuẩn hóa thành f. Với r là CLS sau block 11 qua cùng ánh xạ tuyến tính, thay f bằng norm(f − r(f·r)/(r·r)) riêng sketch, riêng photo hay cả hai. Một vector mỗi ảnh, không thêm tham số. Đây là đối chứng hình học. So CLIP, FP +38,998 [34,413 · 43,853], Qproj +40,025 [35,357 · 44,930]. Không tính toàn bộ mức này cho phép chiếu.

G(I) = 3,749 [2,557 · 5,152], G(−I) = 11,206 [8,789 · 13,759], G(J) = 6,561 [5,211 · 8,116]. Trên tỷ lệ cặp đúng, lần lượt +1,030 / +6,119 / +2,068 điểm. Độ dài riêng CLS chưa giải thích được. Cả hai giả thuyết trong [bản khóa](plan.md) đều [trượt](gates.json). Proj sửa nghiêm ngặt 931.167.293 và làm hỏng 1.086.520.013 cặp khi tách hòa. Đối chứng góc hai phía đạt 68,268.

## Kiểm tra hậu nghiệm

Chỉ sửa sketch tốt hơn chỉ sửa photo **1,918 [0,990 · 2,958]**. Qproj tăng 20/25 lớp, 9.045/14.179 sketch, khoảng bỏ lần lượt từng lớp [0,827 · 1,126]. Tăng 0,899 điểm từ các ảnh đúng vốn sau hạng 1.000 của CLIP gốc. Thành phần AP của ảnh đúng đầu tiên tăng 0,001 điểm, còn lại 1,026. Có 5.296.566 lượt ảnh đúng tiến lên và 4.237.662 lùi xuống. 7.097 sketch tăng AP dù hạng đúng đầu tiên không đổi. Chọn sketch có Δ gần trung vị từng nhóm tăng và giảm. Deer 22750-3 tăng 95,306 → 96,088 dù vẫn có 200 ảnh đúng trong 200. Snail 13169-3 giảm 66,027 → 65,699, ảnh đúng giảm 169 → 168. Cả hai có hạng đúng đầu tiên bằng 1. Quy tắc · Ví dụ và CI (tệp cục bộ).

Kaggle offline, 14.179 truy vấn đơn × 17.100 photo Ext-1, T4 chia chẵn lẻ. CI95 bootstrap ghép 25 lớp, 10.000 lượt seed 42, chỉ dùng để khám phá. Mỗi GPU mất 53–59 giây khởi động và dựng chỉ mục, khoảng 1,22 GB, trung vị 20,0–20,2 ms một lượt worker chung 16 cấu hình. A–B–A, khởi động lại, từ chối hai sketch và điểm theo ID khớp. Probe 3-0 đổi chỗ hai vị trí hòa ngoài 200 của Proj trên cả hai GPU. Chênh số học chỉ số tối đa 2,23 × 10⁻¹⁶. Không chứng nhận bất biến tuyệt đối. [Kiểm tra](validation.json) · 142 đoạn (tệp cục bộ) · [Điểm](metrics.csv) · [Cặp](paired.json) · [Hòa](strict.json) · Đối chứng (tệp cục bộ).

Mã 93683f6e trong experiments/visual_cls_direction. Lưu mã chạy offline trong visual.tgz (tệp cục bộ). Từ thư mục gốc với kho kết quả và phiên sạch dùng lần lượt launch.py --start, pull.py --watch, finish.py rồi asymmetry.py. Không ghi đè thư mục đã chấm. Dùng đường dẫn đầy đủ tới script trong worktree và thư mục kết quả mới có plan.md.

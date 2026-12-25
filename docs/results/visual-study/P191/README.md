# P191 · Tách cập nhật chung và khác biệt giữa 49 patch tại MLP 11

**Loại phép trừ phần trung bình sinh bởi QuickGELU.** Chấm đủ 14.179 sketch Ext‑1 với 17.100 photo, giữ trùng, một sketch RGB mỗi lần, cosine, CLIP ViT-B/32 đóng băng. CI95 ghép theo 25 lớp, 10.000 lần, seed 42. [Kế hoạch](plan.md) · [Tiền lệ](sources.md) · [Kết luận](decision.json).

|Đọc 49 patch|mAP@all|mAP@200|
|---|---:|---:|
|CLIP gốc dùng CLS|30,161|42,341|
|FP|69,159|77,421|
|Psham|70,353|78,495|
|Trừ ở sketch|68,917|77,494|
|Trừ ở photo|68,789|77,890|
|Trừ ở cả hai|68,677|78,030|

So Psham, hai phía cùng trừ giảm 1,675 điểm [−2,895, −0,424]. Sửa 2.064.163.690 cặp, làm sai 2.318.038.307 cặp. Vào và ra top 200 lần lượt 476.927 và 494.554 ảnh đúng. H1, H2 và H3 đều trượt. Không chuyển tập hoặc dò trọng số.

So FP, cùng phép trừ sửa ròng 261.131.548 cặp, thêm ròng 13.385 lượt ảnh đúng vào top 200 và tăng mAP@200 0,608 [0,048, 1,239]. mAP@all giảm 0,482 [−1,252, 0,268]. 9.162 sketch giảm AP. Đếm cặp cho mọi lần đảo hạng trọng số như nhau, AP còn phụ thuộc vị trí. [Đối chiếu](paired.json).

## Phân tích bổ sung sau khi chấm

Đối chiếu cùng ID với A11 của P144. Giữ trạng thái trước MLP 11, thêm riêng trung bình cập nhật, phần lệch hoặc cả hai. Điểm lần lượt là 61,899 khi không thêm, 64,136 với trung bình, 68,318 với phần lệch và 69,159 với cả hai. Phần lệch đóng góp +6,420 [4,529, 8,499] khi đứng riêng và +5,023 [3,063, 7,006] khi đã có trung bình. Riêng ảnh đúng hạng trên 1.000 theo CLIP gốc đóng góp +4,683 khi thêm phần lệch vào A11. Chưa phân biệt được vai trò của key và value, chưa thể gán phần chung cho nhiễu miền. [Phân tích](interaction.json).

Đã đối chiếu 142 đoạn với hai tệp đầy đủ. Khi đảo gallery, 12 trường hợp có sai khác ở độ chính xác số, tối đa 2,22 × 10⁻¹⁶ trên chỉ số, không thay thứ tự top 100, 200, 512. Giữ nguyên KD. Chạy smoke.py, finish.py và components.py trong experiments/visual_activation_mean từ workspace có kho bằng chứng P91, P115, P144, P188 và P191. [Kiểm tra](validation.json) · [Điểm](metrics.csv).

## Đối chiếu dấu trên từng sketch

So FP, 373/4446 sketch có số cặp sửa vượt số cặp hỏng nhưng AP toàn bảng giảm. Trong 4668 sketch tăng AP@200, có 1333 sketch giảm AP toàn bảng. Với số ảnh đúng trong top 200, hai số tương ứng là 3910 và 741. Do đó hai cách đo có thể đổi dấu ngay trên cùng một sketch. Đếm sau chấm bằng discord.py. [Chi tiết](effects.json).

# P1055 · Lược chi tiết bằng đường đi giữa các patch

**Loại.** Pilot Kaggle offline, hai T4, 300 và 252 sketch theo đúng V125 pilot1. Đủ 17.100 và 12.552 photo. Không chấm toàn bộ sketch, không xem TU. Hai split dùng cho phát triển. [Kế hoạch đã khóa](plan.md) · [Phép tính](image/experiments/one_sketch/paths.py) · [Điểm](scores.csv) · [Đối chứng ghép lớp](effects.csv).

|Đường đi ở sketch / photo|Ext-1 mAP@all|Ext-2 mAP@200|
|---|---:|---:|
|CLIP cosine|31,40|38,54|
|FP|69,63|67,80|
|QprojSR|71,24|69,16|
|Mốc cao nhất từng cột cùng mẫu V114, V125|71,87 (V125 B)|70,35 (V125 Sum)|
|Trực tiếp cả hai|55,02|51,06|
|Trực tiếp / nhiều bước, FirstHit|56,28|49,36|
|Nhiều bước / trực tiếp|61,80|57,70|
|Nhiều bước cả hai|63,05|57,10|
|FirstHit thay liên kết photo bằng tích hai phân phối biên|56,33|49,92|

FirstHit thua FP 13,35 [9,42–17,42] và 18,44 [12,83–24,57] điểm. Bootstrap 10.000 lượt ghép lớp, seed 42. Mốc mạnh nhất từng cột dùng để loại, không ghép hai cấu hình thành một phương pháp.

## Vì sao loại

Ngay từ thay vector FP bằng ma trận quan hệ trực tiếp đã mất 14,61 và 16,74 điểm. Bước này đồng thời đổi chuẩn từng patch, trọng số và biểu diễn bậc hai. Không thể quy toàn bộ thiệt hại cho đường đi. Phần riêng của liên kết photo khi cố định hai phân phối biên là −0,046 [−0,238 đến 0,163] và −0,556 [−0,802 đến −0,310]. Không có bằng chứng cho giả thuyết liên kết qua chi tiết bị lược. Chưa đo được người vẽ thực sự lược chi tiết nào.

[Hậu kiểm](diagnostics.csv) so FirstHit với trực tiếp cho +1,26 / +1,34 ở APall và −0,51 / −1,70 ở AP200. Hai CI95 AP200 đều chứa 0. Trên Ext-2 các cặp mà 10 cách đọc đồng thuận và có ảnh đúng khác nguồn ghi nhận 15,77 triệu lượt sửa, 104,68 triệu lượt phá. So với QprojSR, FirstHit đưa 6.405 lượt photo đúng khác nguồn vào top 200 nhưng đẩy 16.667 ra. Phần mất AP200 chủ yếu do các hit sau ảnh đúng đầu tiên (−19,98 điểm). [Số cặp](pairs.csv) · [Di chuyển](moves.csv) · [Đóng góp AP](credits.csv).

Đảo chiều tăng so với đối chứng trực tiếp yếu, vẫn thua FP. Không tiếp tục tinh chỉnh đường đi. Câu hỏi còn mở là liệu chuẩn của từng đóng góp patch bị bỏ trước khi tính quan hệ đã gây thiệt hại bao nhiêu. Cần đối chiếu P581 trước khi quy lỗi cho CLIP.

## Kiểm chứng và tái lập

Cả 552 truy vấn khớp SHA của toàn bộ bảng điểm 25 đối chứng V114, bốn chỉ số, tổng số cặp đồng thuận và ID ảnh nguồn V125. Sai số tối đa khi đối chiếu phép nhân dạng thừa số với 512 × 512 trên 12 ảnh đầu là 1,20e−7 (làm tròn lên). [Ba lượt đổi hạng](rank_audit.csv) với thứ tự gallery khác chỉ thuộc NoPhotoLink và Constant, mỗi lượt đổi hai vị trí ngoài top 200, bốn metric bất biến. Trường exact trong [check.csv](check.csv) vì thế bằng False. Bản a lỗi bộ giải CUDA trước chấm. Bản b giải cùng hệ trên CPU Kaggle FP64, phần còn lại vẫn chạy trên T4. Hai gói mã đã lưu cùng log.

Giải nén ph1055b.tgz trong thư mục mới trên Kaggle offline với hai dataset như V114. Chạy `CUDA_VISIBLE_DEVICES=0 python -Bu image/run.py 1` và `CUDA_VISIBLE_DEVICES=1 python -Bu image/run.py 2`. Để kiểm tra số liệu lưu sẵn, dùng thư mục này tại ket-qua/anh-anh/P1055 cạnh [visual-2](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/d7fca4a/ket-qua/visual-2) với results.zip của V114/full1 và V125/pilot1 đã giải nén. Chạy `python report.py ph1055b`, `python posthoc.py`, `python credits.py`. Hai script bridge và fetch chỉ phục vụ kết nối của máy gốc. APall dùng mẫu số là số ảnh đúng toàn gallery. Phần dư sau hạng 200 có thể gồm sai khác do xử lý đồng điểm khi gọi topk với độ sâu khác. Không suy ra đuôi bằng phép trừ AP200 khỏi APall.

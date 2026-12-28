# P516 · Ghép hai sketch không dùng nhãn

Ghép hai sketch trùng từ đầu DD, không dùng lại, seed 42. Giữ nguyên toàn bộ photo. Đo 12.934 / 11.538 sketch ghép được, không lấy điểm này làm benchmark. Xóa phần giao hai top 32 và giữ mọi từ còn lại. Tên lớp chỉ dùng sau suy luận. CI theo lớp đầu truy vấn điều kiện trên cặp cố định. Kiểm tra ID 32 từ trùng P301. Xem effects.csv.

|Nhóm|Δ Ext-1|Δ Ext-2|
|---|---:|---:|
|Khác lớp|+1,622|+3,367|
|Cùng lớp|−23,136|−23,082|
|Tổng|−17,164|−14,614|

P515b điều kiện hóa theo lớp khác nên lệch mạnh. Ngay cả khi từ đầu không trùng tên thật và có tên trong từ điển vẫn mất 9,315 / 11,419. Liên hệ giữa nhãn và tác động không chứng minh nhãn là nguyên nhân. Chạy run.py launch, run.py check và report.py trên cache P308, P350, P351.
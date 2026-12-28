# P564 · Giá trị của photo khi thay đổi sketch

Phân tích lại [P288](../P288/README.md) bằng đúng từ điển gốc. Đối chứng có nhãn chỉ để chẩn đoán, không phải thuật toán suy luận. Với tên lớp có sẵn, khi top 1 sai, đổi xác suất của tên thật với một vị trí rút đều trong top 5. Không bổ sung cột lớp. Bốn điều kiện dùng chung các lượt rút khi can thiệp cùng phía. Lấy trung bình theo sketch qua seed 42–46 rồi bootstrap ghép cụm lớp 10.000 lượt, seed 42.

| Δ mAP | Ext‑1 @all, 14.179 sketch | Ext‑2 @200, 12.694 sketch |
|---|---:|---:|
| Sửa photo khi giữ DD sketch | +2,86 [1,50, 4,79] | +0,32 [−0,31, 1,18] |
| Sửa photo sau khi đã sửa sketch | +5,34 [3,24, 8,00] | +1,73 [0,24, 4,54] |
| Hiệu hai mức tăng | +2,48 [1,45, 3,74] | +1,41 [−0,36, 4,22] |

Tương tác dương trên cả 5 seed nhưng CI theo lớp còn chứa 0 ở Ext‑2. Khi cùng biết đáp án, hai phía có thể khớp nhờ chung mã lớp như đối chứng [P289](../P289/README.md). Chưa chứng minh cải thiện không nhãn. Khi thử phương pháp mới, cần đo đủ bốn trạng thái, tính hiệu hai mức tăng theo từng truy vấn. Xem [kết quả](effects.csv) và [mã](report.py).

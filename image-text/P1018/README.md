# P1018 · Khi cả hai nhóm patch phản đối P376

P1014 loại khả năng chỉ giải quyết cặp sát điểm. Ở đây xét các cặp còn lại trên mẫu P930. Từ cùng một RGB, tách 49 token sketch trước mọi trao đổi, mỗi nhóm có CLS riêng. Đọc bằng query tự nhiên chỉ trên nhóm đó và giữ toàn bộ gallery F49. So với phân nhóm ngẫu nhiên cùng kích thước. Không dùng hai lượt làm điểm suy luận.

Với mỗi hit của P376 có hạng r và H hit trong cutoff, mỗi cặp nhận trọng số 1/(rH). Chia theo sketch và hai khoảng tỉ số (exp(0,05), 2] và (2, ∞). Ghép lượng đúng và sai bằng trung bình điều hòa trong từng ô. d là tỉ lệ cả hai nhóm phản đối khi P376 sai trừ tỉ lệ khi P376 đúng. Đối chứng độc lập dùng tích hai tỉ lệ biên trong cùng ô.

| Mẫu | d và CI lớp 95% | d trừ ngẫu nhiên | d trừ độc lập | Lỗi đồng thời phản đối |
|---|---:|---:|---:|---:|
| Ext-1 | 3,294 [−2,355, 8,303] | 1,748 | 0,114 | 4,181 |
| Ext-2 | 5,983 [−4,376, 16,479] | −1,341 | −0,215 | 4,202 |

Cột cuối là trọng lượng lỗi theo AP gốc, chưa trừ thiệt hại trên cặp đúng. Không phải mức tăng AP. Không tính được cặp nếu H bằng 0. Loại theo [đăng ký](plan.md). Hai khoảng rộng có thể chưa cân bằng hết độ khó. So với P933 và P943, hai nhóm không chia sẻ ngữ cảnh sketch, vẫn chung photo và từ điển. Không suy ra hình học luôn vô ích. T4 mất 219,65 / 144,78 giây. P1018b sửa tên biến, giữ kết quả lỗi trong nhật ký thiết kế. Chạy report1018.py. [Bảng](effects1018.csv). Bootstrap ghép lớp 10.000 seed 42.

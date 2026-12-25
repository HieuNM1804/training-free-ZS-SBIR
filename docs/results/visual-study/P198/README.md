# P198 · Bỏ đường quay lại qua key làm hỏng nhiều cặp hơn số sửa được

**Loại trên Ext‑1.** Khi patch i đọc j ở block 11, bỏ ảnh hưởng trực tiếp của i lên key của j qua attention và MLP 10. Giả thuyết là i ưu tiên j vì j vừa nhận tin từ i. Nếu đúng, phải thắng cả bỏ cạnh khác lẫn thay cùng góc. Key thua cả hai. Chưa kiểm tra đường đi dài hơn. [Khóa](plan.md) · [Tiền lệ](sources.md) · [Điểm](metrics.csv) · [Chênh lệch](paired.json) · [Kết luận](decision.json).

|Chế độ|mAP@all|So với FP [CI95]|
|---|---:|---:|
|CLIP|30,161| |
|FP|69,159|0|
|Qproj|70,186|+1,027|
|P01|70,326|+1,167|
|Psham|70,353|+1,194|
|Key|69,100|−0,059 [−0,095, −0,025]|
|Riêng sketch|69,135|−0,024 [−0,044, −0,005]|
|Riêng photo|69,124|−0,035 [−0,056, −0,014]|

So với FP, Key tăng 7/25 lớp, sửa 52.698.905 và làm hỏng 74.351.605 cặp theo KD. Có 18.771 lượt ảnh đúng vào top 200 và 19.925 ra. So Psham giảm 1,253 [−1,999, −0,527], 365.554 vào và 397.720 ra. So Null giảm 0,055, so Angle giảm 0,041. Đối chứng tính lại nguyên trạng lệch FP dưới 0,000001 mAP. Loại cả hướng can thiệp này. Không chọn ablation khác. Bước kế tiếp kiểm tra liệu dấu tăng của từng patch qua key có cùng dấu với nội dung nó ghi qua value.

Kaggle offline hai T4, mỗi sketch RGB độc lập, 14.179 truy vấn và 17.100 photo. 10.000 lần lấy mẫu cụm lớp ghép, seed 42. Đã đối chiếu toàn bộ 142 đoạn. Mỗi GPU 9 phép thử với 14 cấu hình. Điểm khớp sau căn ID. Đảo gallery có 28 sai khác số học tối đa 2,23e−16, không đổi vị trí top 100, 200, 512 ở các ca kiểm tra. Chưa khớp tuyệt đối mọi chỉ số. Hai lượt xử lý đồng thời mất 2.250 và 2.212 giây tính cả 14 điều kiện. Chạy launch.py, smoke.py, test_edges.py, launch.py --start, pull.py --watch rồi finish.py. Tệp riêng từng ảnh nằm ngoài Git.

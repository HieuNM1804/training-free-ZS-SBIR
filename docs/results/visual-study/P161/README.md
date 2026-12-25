# P161 · 20,82 điểm mất ở ảnh đúng sau hạng 1.000

Psham đạt 70,353 mAP. Phân rã **29,647 điểm mất** của chính cấu hình này, không điều kiện hóa trên các cặp CLIP đã sai. Cùng thứ tự KD của P158 cho cả 22 cấu hình trên 14.179 sketch và 17.100 photo, kể cả bản trùng. So từng ID qua 142 đoạn với hai tệp đầy đủ. Kiểm tra 14 bài giả lập kể cả đồng điểm. Đổi thứ tự gallery có sai khác tại hòa KD. Chỉ chẩn đoán trên Ext‑1. Tỷ trọng hòa ước lượng 0,000093%.

|Hạng của dương|Điểm mất [CI95]|Đã sai ở CLIP|Ảnh nguồn thắng âm khi dương khác thất bại|
|---|---:|---:|---:|
|1–200|1,338 [1,041, 1,666]|61,60%|12,78%|
|201–1.000|7,492 [6,044, 9,035]|62,31%|45,62%|
|Sau 1.000|20,817 [17,036, 24,737]|64,52%|57,02%|

H1 đạt, 63,83% [57,58, 70,09] đã sai ở CLIP. H2 trượt, 53,20% [48,49, 57,60] trong đó sai cả ở B10, A11 và FP. H3 trượt, xét hợp các thay đổi phía photo chỉ đảo lại 31,15% [28,09, 34,50] lỗi chung với FP. Hai thay đổi phía sketch đảo 13,78%, số phép thử không bằng nhau. Đây là tỷ lệ có ít nhất một cấu hình xếp đúng trên cặp, không phải điểm của một mô hình.

H4 trượt trên tổng thể, 52,15% [47,40, 56,60]. Nguồn vượt đối chứng lấy một dương khác ngẫu nhiên 14,38 điểm phần trăm [10,98, 17,44]. Cần cân bằng độ dễ của các nguồn ở P162. Không dùng ID nguồn khi chấm.

Tổng mất theo vùng tính đúng bằng AP. Các tỷ lệ theo cặp là ước lượng phân tầng, hai seed 42 và 43 chênh tối đa 0,0231 điểm phần trăm trên bốn giả thuyết. CI ghép 25 lớp 10.000 lượt. Vị trí dương quyết định vùng, kết quả không đặt trần cho mAP khi sửa đầu bảng. [Kế hoạch](plan.md) · [Tỷ lệ](decision.json) · [So cặp](paired.json) · [Xác minh](validation.json).

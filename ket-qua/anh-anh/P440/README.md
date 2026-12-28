# P440 · Lỗi đồng thuận khi ngắt từng cập nhật

Loại. Dùng 1.000 / 840 sketch P350, 22 phép ngắt attention hoặc MLP ở block 1–11. Chấm toàn gallery với DD. Quan sát cặp chỉ trong top 200 của DD, đòi thứ tự nghiêm ngặt cùng chiều ở cả bốn đầu đọc P376. Có 376 / 578 sketch có cặp đủ điều kiện. Các số trung bình giữ cả truy vấn không có cặp.

|Quan sát trên mẫu|Ext-1|Ext-2|
|---|---:|---:|
|Sửa trừ phá cao nhất, hòa bất lợi|−14,299|−18,787|
|Sửa trừ phá cao nhất, hòa có lợi|−14,164|−18,561|
|Số can thiệp dương khi chỉ yêu cầu DD, hòa bất lợi|6|4|
|Chênh mAP ít âm nhất trong 22|−1,440|−1,904|

Không ứng viên nào đáp ứng điều kiện ở nhóm khó hoặc tổng thể sau khi dùng khoảng bootstrap đồng thời cho 22 thay đổi trong từng split và nhóm. Độ rộng nửa khoảng cho tổng thể là 83,629 / 233,748 cặp mỗi sketch. Không khẳng định hiệu ứng âm có ý nghĩa cho mọi cập nhật. Chọn cửa sổ bằng DD là một điều kiện của phép đo. Có thể làm mất các cặp đúng ngoài cửa sổ. Điểm P350 trùng từng AP, bốn đầu đọc khớp P376 trong sai số dưới 0,0001 điểm. Hai lần chạy DD giữa P350 và P376 chênh tối đa 0,0048 / 0,0067 điểm.

Chạy launch.py, fetch.py, report.py sau P350, P351 và P376 trên training-free.ipynb. [Kế hoạch](plan.md) và [kết quả](pairs.csv).

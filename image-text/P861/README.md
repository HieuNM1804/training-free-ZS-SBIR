# P861–862 · Đổi một câu trên 32.875 từ

[Thiết kế](plan.md) · [Kiểm tra](check862.csv) · [Phân rã](results862.csv) · [Mã](p862.py)

P861 trượt chuẩn tái lập với sai số lớn nhất 0,03354 điểm AP so với P376 Ext‑2. P862 dùng lô 8 photo và phép nhân 4 hàng như P308 và P376, chỉ nhận một sketch RGB mỗi lượt. Sai số lớn nhất dưới 0,00003 điểm AP trên cả hai split. Giữ nguyên ngưỡng 0,01. report.py lưu lần trượt, dùng report862.py cho kết luận. Lệch khi dựng lại điểm đã đổi câu dưới 0,0033 điểm AP.

|Lớp|Δ AP|Chung|Riêng [CI 95%]|
|---|---:|---:|---:|
|parrot|+2,930|+2,196|+0,735 [0,385, 1,100]|
|chicken|−0,626|−0,558|−0,069 [−0,174, 0,028]|
|window|+3,567|+3,035|+0,531 [0,176, 0,881]|
|door|−2,378|−2,035|−0,343 [−0,626, −0,080]|

Cùng hai cặp, câu và quy tắc hậu kiểm P860. Kết quả có nhãn, không công nhận mAP. Khi thay một logit, dịch log odds không phụ thuộc các từ giữ nguyên. Điều được kiểm tra lại là tác động lên AP. Có 1.176 / 1.132 truy vấn. CI ghép theo nguồn 10.000 seed 42, giữ dịch chung cố định.

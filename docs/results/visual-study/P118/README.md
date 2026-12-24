# P118 · Cùng mAP có sửa cùng lỗi trên Ext‑1?

P01 và Psham cùng đảo 2.127.525.909 trong 3.784.590.973 bộ ba mà ít nhất một bên đảo so với FP. Dự đoán giao trên hợp vượt 50% đạt cho mọi thay đổi. Riêng các lần sửa, dữ liệu biên chỉ chặn được tỷ số trong khoảng 42,74–75,48%. Đây là khoảng nhận dạng, không phải CI. Không kết luận phần lớn lỗi cùng được sửa.

|So sánh|Giao/hợp % [CI95]|Cùng sửa % [cận]|Cùng hỏng % [cận]|Đổi thành viên đúng @200 %|ΔAP tuyệt đối trung bình|Sketch trái dấu|
|---|---:|---:|---:|---:|---:|---:|
|P01 so Psham|56.22 [54.41, 57.92]|42.74–75.48|36.26–78.72|50.12|1.288|2016|
|P01 so P00|42.93 [40.66, 45.48]|29.82–65.92|21.25–64.36|39.38|2.144|3778|
|P01 so Q01|15.14 [13.30, 16.88]|6.54–29.66|3.80–25.00|10.57|3.727|8435|
|P01 so Qproj|23.06 [20.90, 25.66]|14.77–41.30|4.96–36.18|18.79|1.897|4414|
|P01 so B01|39.87 [37.81, 42.14]|29.32–61.45|21.30–54.29|48.04|2.998|4983|
|Fcut so Mean|40.12 [37.51, 42.49]|20.29–71.44|36.02–44.05|48.51|17.057|375|
|Fcut so Linear|8.97 [8.13, 9.84]|3.04–36.21|3.28–10.72|17.83|16.224|3844|
|Fcut so Angle|52.03 [50.14, 53.79]|19.20–80.89|47.25–61.05|55.71|6.984|504|
|Fcut so Norm|18.13 [16.69, 19.58]|20.46–40.43|13.79–17.58|28.55|15.514|2506|

Nếu d là số cặp khác thứ tự, số cùng đổi là (d(FP,A)+d(FP,B)−d(A,B))/2. Áp dụng theo từng sketch với thứ tự KD kể cả hòa. Phép tính tương tự dùng cho sự thay đổi thành viên đúng trong top 200. Tất cả tỷ lệ là giao chia hợp. Lấy lại mẫu theo lớp 10.000 lần, seed 42. [Kế hoạch](plan.md).

Phân tích bổ sung có nhãn sau chấm, nếu luôn chọn AP cao hơn giữa P01 và Psham cho từng sketch, cận trên là 70,984. Không dùng trong truy hồi. Số liệu (tệp cục bộ).

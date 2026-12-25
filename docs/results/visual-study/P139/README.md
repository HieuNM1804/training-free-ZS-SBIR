# P139 · Làm đều các hướng chung giữa head làm mất điểm

**Loại.** Đạt 67,083 trên 14.179 sketch × 17.100 photo Ext‑1. Kém đối chứng tráo vị trí Psham 3,270 điểm [−4,811, −1,735], thua 21/25 lớp. Phép làm đều cả hai miền còn kém chia ngẫu nhiên các kênh 0,506 điểm. CI của chênh lệch sau chứa 0. Chưa chứng minh khuếch đại theo head là lỗi. Đối chứng Within chỉ đạt 64,550 và Null đạt 51,501. Thành phần bị triệt tiêu mang thông tin, nhưng phục hồi nó đồng thời thay đổi hình học. Xem [kế hoạch](plan.md).

|Cách đọc|mAP@all|@200|Both trừ hàng, CI95|Sửa / hỏng|Vào / ra 200|
|---|---:|---:|---|---:|---:|
|CLIP|30.161|42.341|+36.922 [+32.323, +41.684]|26321420457 / 3261611148|1345996 / 436112|
|FP|69.159|77.421|-2.076 [-3.089, -1.074]|1700345944 / 2095853282|194027 / 248692|
|Qproj|70.186|78.325|-3.103 [-4.578, -1.677]|1916100455 / 2626299232|228309 / 310738|
|P01|70.326|78.678|-3.244 [-4.718, -1.796]|2112062512 / 2837731749|324543 / 416425|
|Psham|70.353|78.495|-3.270 [-4.811, -1.735]|2079663652 / 2990177155|409065 / 494742|
|Fake|67.588|76.015|-0.506 [-1.039, +0.002]|·|·|
|Both|67.083|75.740|·|·|·|
|Sketch|68.899|77.007|-1.817 [-2.454, -1.213]|868297502 / 1522530173|124635 / 166657|
|Photo|69.086|77.510|-2.003 [-2.894, -1.173]|990498520 / 1590176601|144367 / 201352|
|White|67.483|75.707|-0.401 [-0.839, +0.010]|·|·|
|Within|64.550|74.145|+2.533 [+1.498, +3.600]|·|·|
|Null|51.501|66.355|+15.581 [+12.163, +19.169]|·|·|
|NullFake|52.858|66.550|+14.224 [+11.276, +17.307]|·|·|
|WithinFake|65.529|74.542|+1.553 [+0.631, +2.507]|·|·|
|PosQ|69.258|77.638|-2.176 [-3.480, -0.828]|·|·|
|PosP|68.289|76.853|-1.206 [-2.453, -0.003]|·|·|
|NegQ|68.208|76.659|-1.125 [-2.338, +0.052]|·|·|
|NegP|69.337|77.826|-2.255 [-3.591, -0.878]|·|·|

So FP, AP ngoài ảnh đúng đầu tiên giảm 2,075 điểm. Bảng đếm theo thứ hạng KD. Số đổi dấu nghiêm ngặt riêng ở strict.json, phân rã theo hạng gốc CLIP trong paired.json. Bootstrap ghép 25 lớp 10.000 lượt, seed 42. Đổi thứ tự gallery giữ nguyên điểm và khớp sau căn chỉ số. Probe 5-0 của Both thay thứ tự hai vị trí trong 512, không đổi tập hay hạng top 200. Chưa đạt bất biến thứ hạng tuyệt đối. Không chuyển giao.

Kaggle offline hai T4, một sketch mỗi lượt, đầy đủ mọi ảnh trùng. Độ trễ trung vị 25,64 và 25,57 ms cho cả gói đối chứng. Dựng chỉ mục cùng khởi động 72,2 và 63,6 s. Chỉ mục đạt đỉnh 1.850.731.008 byte theo worker. Kiểm tra toán tử qua geometry.py và stability.py. Dùng gói P115 đã khóa, launch.py --start, pull.py --watch rồi finish.py trong workspace. Hai thiết bị đều khớp phân đoạn với toàn bộ tệp và tái lập từng truy vấn CLIP, FP, Qproj, P01, Psham. Không đưa dữ liệu riêng hoặc checkpoint lên Git.

# P235 · Sketch sai ở bước nào khi qua từ?

Ngày 26/12/2026. Chẩn đoán trên Sketchy Ext-1 dùng cho phát triển. Chạy offline 14.179 truy vấn riêng, 17.100 photo giữ trùng. CLIP ViT-B/32 đóng băng, một từ điển 32.875 token, scale 100. Không học, không augmentation. Chỉ evaluator ghép tên và ảnh nguồn. Mỗi bản vẽ góp một AP@all theo lớp. CI95 ghép theo lớp, 10.000 lượt, seed 42. Các phép phân nhóm hậu nghiệm mang tính mô tả.

## 1. Trượt tên tập trung ở sketch

Trúng tên nghĩa là tên đơn nguyên văn có trong top 10 trên cả từ điển. Loại teddy_bear và wine_bottle khỏi phép đo tên, vẫn chấm đủ 25 lớp. Lấy từng sketch ghép với photo nguồn, nên các photo nguồn được tính theo số sketch. Tỷ lệ trúng là 56,64% và 80,49%. Chênh 23,85 điểm phần trăm [11,64 đến 34,19]. Cùng prompt drawing chênh 21,21 điểm và cùng prompt photo chênh 24,08. Trên toàn gallery đo được tên, tỷ lệ là 75,41%.

|Tên trượt|Cặp|AP dot|AP cosine|Tỷ lệ tổng mất AP dot trong 23 lớp|
|---|---:|---:|---:|---:|
|Chỉ sketch|4.328|51,20|39,28|65,71%|
|Chỉ photo nguồn|1.203|93,17|92,67|2,56%|
|Cả hai|1.354|51,15|45,10|20,58%|
|Không bên nào|6.220|94,23|93,44|11,16%|

Một photo nguồn chỉ là một trong nhiều ảnh đúng. Không thể diễn giải tỷ lệ trên thành phần trăm lỗi nhân quả của encoder. 1.876 trong 5.682 sketch trượt tên vẫn đạt AP dot từ 80 trở lên. Từ đồng nghĩa, tên đa nghĩa và mức chi tiết của hình vẽ đều có thể ảnh hưởng.

## 2. Xếp hạng và khớp tên đo hai việc khác nhau

Ở Route, với hai phân bố từ x và y, dot = cosine × ||x|| × ||y||. Cố định sketch thì chỉ chuẩn photo có thể đổi hạng về mặt đại số. Dot 76,721 và cosine 71,925 trên cùng đầu ra, chênh +4,796 [2,935 đến 6,701]. Nhóm chỉ sketch trượt tên đóng góp 3,639 điểm. Dot tạo thêm 464 truy vấn không có ảnh đúng trong top 200 và cứu 90 truy vấn. Có 385/464 trường hợp AP toàn danh sách vẫn tăng.

Trên 1.575 ảnh nguồn có cả bản vẽ trúng và trượt tên, tính chênh AP trung bình hai nhóm trong từng nguồn rồi lấy trung bình nguồn. CLIP ảnh gốc chênh 18,66. Route thuần ảnh chênh 37,35. Qua từ, dot chênh 37,32 và cosine 48,22. So với Route, thay đổi −0,03 [−4,61 đến 4,64] và +10,88 [5,31 đến 16,59]. Cách chia nhóm dùng top 10 của Route, có thể phản ánh độ khó của bản vẽ.

## 3. Can thiệp đơn phía

Chuyển từ Route sang đọc trực tiếp tín hiệu 49 patch phía sketch, vẫn giữ β cuối, tăng khớp tên 11,58 điểm phần trăm. Bỏ thêm β tăng 1,66 [−2,93 đến 5,97]. Đọc trực tiếp thay cả CLS residual, bias và MLP. Phép đo này chưa tách riêng ba thành phần.

|Can thiệp so với Route|Δ dot|Δ cosine|Trống top 200 dot|Trống cosine|
|---|---:|---:|---:|---:|
|QFP|+0.555|+3.806|1190|1005|
|PFP|+0.403|+3.204|993|835|
|FP|-0.315|+3.327|1107|1009|
|QImg0|-7.110|-8.278|686|508|
|PImg0|-5.591|-3.279|885|837|
|QTxt0|-0.356|-0.660|1059|644|
|PTxt0|-0.135|-0.189|1018|621|
|QAlt|-2.752|-1.388|1288|773|
|PAlt|-0.193|-0.076|1007|653|

Q là sketch, P là photo, Img0 và Txt0 bỏ β cuối ở encoder tương ứng. Alt đổi tiền tố. FP dùng tín hiệu 49 patch trực tiếp không β. QFP chỉ tăng dot 0,55 [−2,17 đến 3,66]. Trong 993 sketch trống top 200 dot đo được tên, 988 trượt tên ban đầu. QFP khôi phục 71 trong 988 trường hợp này, 917 vẫn trượt. Chưa đủ bằng chứng kết luận mọi lỗi do encoder ảnh.

Dữ liệu chi tiết trong modes.csv, paired_gap.json, factor.json, decision.json và dot_by_group.json. Sai khác trung bình lớn nhất so bảy mốc cũ dưới 0,0001 mAP. Một truy vấn CLIP gốc đổi trạng thái trống. Gói chạy thành công là visual235a và visual236b. Lượt 236a lỗi import trước chấm. Lượt P223 riêng bị chặn do GPU bận, không dùng kết quả P223 ở đây.

Các nhóm chồng lấp được kiểm tra trong blank_profile.json. Đối chiếu theo từng nguồn trong paired_gap.json là phân tích hậu nghiệm. Điểm tên trong factor.json tính theo mẫu. Chênh trong literal.json tính trung bình đều theo lớp.

# P952–954 · Giữ đúng vị trí chưa đủ để nhận ra lớp

P952–953 kiểm tra lỗi đồng nhất bố cục ảnh nguồn với bằng chứng ngữ nghĩa. P954 dùng thông tin từ vựng chung vẫn chỉ cải thiện rõ khi so với ảnh nguồn. Loại cả hai. Chưa biết bằng chứng vùng trong từng ảnh có chọn được từ phù hợp hay không.

Mẫu P930 có 1.000 / 840 sketch và 17.100 / 12.552 ảnh. Tỷ lệ thắng %, không phải điểm mAP. Bootstrap theo lớp 10.000 lượt seed 42. CI95 của kiểm tra chính, theo thứ tự Ext-1 / Ext-2.

|So sánh|P953|P954|
|---|---|---|
|Ảnh nguồn thắng ảnh khác cùng lớp|72,24 / 72,13|73,72 / 73,88|
|Ảnh trong lớp khác nguồn thắng ảnh sai|53,13 / 53,29|53,37 / 53,49|
|Ảnh đúng giữa hai ảnh sai sát P376|50,40 [46,90, 53,90] / 47,06 [43,70, 50,35]|51,20 [47,30, 55,30] / 48,11 [44,47, 52,05]|
|Cùng phép thử, DD|50,60 / 52,16|52,60 / 52,99|

Mỗi thử nghiệm chọn bộ ba theo P931b, đủ 1.000 / 476 ở P376. Nguồn chỉ dùng sau khi chốt điểm. Tín hiệu conv1 là đại lượng thay thế cho nét, chưa có chú thích nét. Trừ trung bình theo đối xứng lưới không loại được mọi thiên lệch vị trí. P954 dùng lại bằng chứng sketch.

[Thiết kế](plan.md) · [Điều kiện](plan954.md) · [P953](effects953.csv) · [P954](effects954.csv). Chạy qua transfer.py abd630 MÃ launch và fetch.py MÃ lần lượt p952b, p953, p954 sau P946 rồi chạy report953.py, report954.py. P952 lỗi tên biến trước khi trích xuất. Thời gian trích xuất 116,9 / 96,9 giây. P953 so trực tiếp 1,12 / 1,00 giây sau khi xây bộ nhớ. P954 194,0 / 118,2 giây. Kênh kiểm tra P953 khớp hoàn toàn.

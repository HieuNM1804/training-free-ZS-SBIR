# P428 · Dịch từ bản vẽ sang ảnh theo danh từ của sketch

Loại theo kế hoạch. Cùng một ảnh RGB, CLIP ViT-B/32, β=90, mỗi lần chấm một vector sketch và photo DD bằng dot. Mẫu P350, 40 sketch mỗi lớp, 1.000 / 840 truy vấn trên đủ 17.100 / 12.552 ảnh. Chênh lệch dùng bootstrap cụm lớp ghép cặp 10.000 lần, seed 42.

|Phép đọc|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Dịch theo danh từ liên tục|71,008|68,307|
|Chênh với DD, CI 95%|−5,414 [−7,730, −3,321]|−6,201 [−10,380, −2,203]|
|Dấu ngược|75,368|70,662|
|Dịch chung|72,110|68,915|
|Trung bình các dịch|71,241|68,722|
|Dịch theo top 1|69,226|66,988|
|Tráo danh từ|71,960|68,860|

Có 13 / 3 tên vào top 32 nhưng 162 / 89 rời đi. Cosine trung vị giữa hướng theo sketch và hướng chung đạt 0,885 / 0,885, với trung bình các dịch đạt 0,946 / 0,945. So với hướng chung mất thêm 1,102 / 0,608 điểm, CI chỉ âm trên Ext-1. Không có bằng chứng lợi thế của ngữ cảnh liên tục. Kết quả bác bỏ phép cộng cụ thể trong [kế hoạch](plan.md). Chưa đo hiệu ứng của mọi cách căn chỉnh miền. Không thử hệ số khác.

Dùng môi trường P414, chạy launch.py, fetch.py, report.py với các cache P308, P350, P351 trên Kaggle offline. Bản dựng lại text lệch tối đa 8,95e-7, mọi top 32 và AP DD trùng P350. Xem [scores.csv](scores.csv) và [vs.csv](vs.csv). Các cột gain trong npz lần lượt là chuẩn của dịch theo sketch, tráo, tuyến tính, top 1, chung và hai cosine với tuyến tính, chung.

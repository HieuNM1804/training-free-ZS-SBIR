# P234 · Số ảnh đúng và dư địa còn lại

Trên Sketchy Ext-1, giữ các sketch có biên dương trước và sau như P233, ước lượng mức tăng ở các ảnh sau hạng 1.000 trong CLIP gốc trừ nhóm còn lại. Dùng hai mẫu số theo [kế hoạch](plan.md). Mỗi ô ghi cận dưới và cận trên theo điểm phần trăm rồi đến bao ngoài của khoảng bootstrap ghép lớp 95%, 10.000 lượt seed 42. Số ảnh được tính theo phần trong lớp, mỗi truy vấn nặng như nhau.

|Thay đổi|Theo số ảnh|Theo dư địa|
|---|---:|---:|
|Best202-SketchOn|6.72 đến 7.60 [4.09, 10.66]|-5.20 đến 19.02 [-21.24, 26.40]|
|DD01-DD11|8.86 đến 10.33 [5.37, 14.35]|-14.02 đến 19.41 [-28.23, 29.17]|
|DP01-DP11|7.56 đến 8.85 [4.30, 12.62]|-12.58 đến 16.54 [-28.34, 25.84]|
|NativeQOff-CLIP|0.45 đến 2.33 [-3.06, 5.40]|-12.59 đến -5.72 [-19.89, 0.41]|
|PD01-PD11|9.50 đến 11.21 [5.62, 15.81]|-17.63 đến 16.43 [-26.47, 23.67]|
|PL-BothL|7.51 đến 8.92 [4.24, 12.71]|-14.90 đến 17.56 [-31.33, 26.71]|
|PP01-PP11|8.39 đến 10.03 [4.86, 14.24]|-19.14 đến 13.02 [-28.34, 19.29]|
|ProfileP-Best202|1.26 đến 1.40 [0.45, 2.30]|0.86 đến 5.58 [-9.01, 13.00]|
|TextQOff-TextNative|4.11 đến 5.20 [1.47, 8.11]|-5.66 đến 3.21 [-15.60, 8.30]|

H1 đạt ở Route với ít nhất 22 lớp dương. H2 chưa phân định. H3 chỉ đạt theo số ảnh, chênh 3,83 đến 4,22 điểm [2,38, 6,02] ở 22 lớp. H4 không đạt đồng thời hai tiêu chí. Đây là phần đóng góp tương đối trong mỗi nhóm. Các con số không phải thay đổi mAP toàn tập.

Không lưu số ID theo hạng CLIP. Cận dùng AP cộng với một phần tổn thất đã biết và giới hạn precision theo từng hạng. Kiểm tra cận trên 400 bảng tổng hợp có số đếm chuẩn, không thấy vi phạm. Mỗi tệp có thể cho cận hơi khác vì số phép đo cũ khác nhau. Xem [phép tính](bounds.md) và [mẫu số cùng các cận](decision.json). Chạy check.py từ thư mục chứa ket-qua.

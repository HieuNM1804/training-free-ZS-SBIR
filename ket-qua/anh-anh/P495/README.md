# P495 · Tách các thành phần của block cuối

Chẩn đoán trên 1.000 / 840 sketch, 40 mỗi lớp. Giữ nguyên gallery DD đầy đủ, từ điển 32.875 tên và dot. Mỗi can thiệp giữ nguyên activation từ lần chạy DD. Các đường đi không chuẩn hóa lại chỉ dùng hậu kiểm. Tính Shapley chính xác từ 16 tổ hợp, CI 95% bootstrap ghép cặp theo lớp 10.000 lượt, seed 42. Đây là đóng góp trung bình trên các ngữ cảnh can thiệp, khác hiệu quả của việc bỏ một thành phần từ DD.

|Can thiệp từ DD|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|Bỏ đóng góp MLP, giữ σ, chuẩn hóa L2|76,358|73,859|
|Chỉ giữ patch|78,009|68,994|

Bỏ phần tuyến tính của MLP với σ gốc theo [P498](../P498/README.md) tăng ròng 58 / 75 lượt trúng top 32. ΔmAP −0,065 [−1,501, 1,235] / −0,649 [−3,183, 1,597]. Loại. Phân bổ Shapley cho việc bỏ MLP là +4,673 / +2,731 điểm trên các đường đi. Không được báo các giá trị này như mức tăng của phương pháp. Chỉ đổi mẫu số chuẩn hóa từ DD sang chuẩn của riêng patch giữ nguyên top 32 nhưng đổi mAP −0,147 / −1,107, CI Ext-2 [−1,937, −0,253].

Tái lập từ cache P484, P350, P351 và P308 bằng run.py launch, run.py check, report.py, direct.py và hits.py. Kiểm tra bốn đầu ra với P491, lệch AP tối đa 0,00093 điểm, không sai chỉ báo top 32. Kiểm tra biên cặp ảnh P494, lệch dưới 4e−7. Xem direct.csv, shapley.csv và hits.csv. Nhóm được xác định sau can thiệp chỉ dùng kế toán điểm.

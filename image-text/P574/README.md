# P574 · Sketch biểu diễn bằng một tập giả thuyết lồng nhau

**Loại.** Cùng 40 sketch mỗi lớp như P350, đủ 17.100 / 12.552 photo gồm mọi bản trùng. Chấm 1.000 / 840 truy vấn. Mỗi ảnh cho một phân bố DD trên cùng 32.875 từ. Sắp q giảm dần, chọn tập r từ đầu với xác suất r(qᵣ−qᵣ₊₁). Điểm là xác suất từ do photo sinh thuộc tập đó, tính chính xác bằng ∑ᵢ pᵢ ∑ⱼ min(qᵢ,qⱼ). Đây là phép chuyển xác suất sang độ khả dĩ đã biết. Không tăng số tham số, không chọn r, không lấy mẫu. [Kế hoạch](plan.md).

| Quy tắc | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD |76,423|74,508|
| Tập ở sketch |67,762|72,511|
| Tập ở photo |47,986|47,287|
| Căn xác suất sketch rồi chuẩn hóa |74,406|74,878|

So DD, chênh −8,661 [−11,370, −6,068] / −1,997 [−5,481, +1,301]. CI 95% bootstrap ghép cụm lớp 10.000 lần, seed 42. Chỉ 1/25 và 8/21 lớp tăng AP. Tỷ lệ ảnh đầu cùng lớp tăng 3,90 / 2,26 điểm nhưng P@200 mất 2,93 / 4,46. Nhóm cả hai quy tắc cùng đúng ở hạng đầu đóng góp −8,72 / −2,40 điểm vào chênh mAP trên toàn mẫu. Đây là đóng góp có trọng số theo tần suất nhóm. Mở rộng giả thuyết có thể cải thiện ảnh đầu trong khi làm hỏng thứ tự các ảnh còn lại. Không suy diễn mọi từ ngoài top 1 đều có hại.

[Mỗi cấu hình](scores.csv) · [Phân rã theo kết quả ở hạng đầu](outcomes.csv). Dùng cache P308, chạy run.py launch rồi run.py check. Chạy report.py và outcomes.py để tái lập từ terms*.npz cùng P350/residual350a. Kiểm tra evaluator và tập con photo ở hai đầu mỗi split, sai số tối đa 8,35e−7. Sai lệch AP tuyệt đối trung bình của DD dưới 0,00014 điểm so với cache P350.

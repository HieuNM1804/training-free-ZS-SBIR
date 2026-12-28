# P510 · Chọn từ ngoài tên qua hai split

Chỉ chẩn đoán trên 4 lớp chung, 2.231 sketch mỗi split. Với mỗi sketch, loại đúng tọa độ tên lớp trong 32 từ DD, dùng AP theo nhãn trên nửa gallery của split kia để chọn, đo trên nửa đối diện của split đích rồi đảo vai. Cùng phép chia P302 theo hash posterior. Chưa chứng minh hai nguồn độc lập. Cả hai split là tập phát triển, độ sâu KD khác nhau, CI theo 4 lớp chỉ mô tả. Không dùng cho xếp hạng thực tế.

|Chọn theo|Ext-1|Ext-2|
|---|---:|---:|
|Từ hợp lệ đầu tiên|52,415|62,726|
|Nửa kia cùng split|80,322|88,796|
|Nửa kia khác split|75,816|86,488|

Chọn từ khác split chỉ trùng 37,024% với lựa chọn cùng split. Giảm 4,506 / 2,308 điểm. Không kết luận thay thế tương đương từ tỉ lệ trùng. Tái lập với report.py sau P301 và P302. Xem transfer.csv và effects.csv.
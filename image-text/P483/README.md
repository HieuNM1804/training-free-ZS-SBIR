# P483 · Thay ngữ cảnh tên khi biểu diễn sketch

**Loại.** DD cố định cùng từ điển và RGB. Ở mỗi tên, lấy phần của hướng photo đã trừ tâm vuông góc với hướng drawing đã trừ tâm. So tên đúng hạng sau 512 với các từ tại 16 vị trí bên trên và bên dưới. Ghép cùng từ trên tối đa 10 sketch khác lớp trong hệ số hạng 1,05.

|Thống kê|Ext-1|Ext-2|
|---|---:|---:|
|Ghép được|1.918/1.929|2.357/2.369|
|Thắng theo hướng photo trực giao|49,16%|49,90%|
|Thắng ở lớp khác|46,06%|46,97%|
|Chênh điểm phần trăm|3,10 [−0,07, 5,70]|2,93 [−0,94, 6,11]|
|Số lần vào 32 trên nhóm ghép, photo trực giao hoặc photo gốc|0|0|

Không đủ bằng chứng phần còn lại trong P482 có thể đọc ra bằng thay ngữ cảnh này. Không chấm mAP. Bootstrap 10.000 lần theo lớp đích seed 42, đối chứng cố định. Từ P469 chạy resume.py launch, resume.py check, matched.py. [Số liệu](test.csv).

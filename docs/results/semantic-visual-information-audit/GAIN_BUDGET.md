# Phần tăng mAP của 64-NN trên Sketchy

Cả hai split dùng toàn bộ sketch và gallery unseen trên Kaggle L4, cùng seed 42, template và thang logit với Semantic Dot. Mỗi ảnh trong đối chứng 64-NN được thay bằng trung bình vector xác suất từ vựng của 64 ảnh gần nhất trong không gian ảnh CLIP, loại chính nó. Một sketch chấm lại toàn bộ gallery.

| Phép đo (%) | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot | 75,344 | 77,102 | 72,674 | 71,095 |
| 64-NN của từng ảnh gallery | 80,145 | 79,941 | 75,730 | 73,622 |
| Dùng nhãn xếp hoàn hảo 64 vị trí đầu của Semantic Dot | 75,712 | 77,102 | 79,173 | 71,095 |

Phép đo dùng nhãn chỉ đổi thứ tự 64 ảnh đầu. Đưa mọi ảnh đúng lên trước mọi ảnh sai trong 64 vị trí này tạo ra mAP lớn nhất có thể khi tập ứng viên và toàn bộ phần đuôi giữ nguyên. Trên Ext-1, trần tăng là 0,369 điểm. Vì thế một phần lớn mức tăng 4,801 điểm của 64-NN đòi hỏi thay đổi ở ngoài phạm vi hoán vị này. Trên Ext-2, trần tương ứng là 6,500 điểm. Precision ở cả hai ngưỡng giữ nguyên cho từng sketch theo định nghĩa.

| Trạng thái của Semantic Dot | Số sketch Ext-1 | Đóng góp vào ΔmAP toàn Ext-1 | Số sketch Ext-2 | Đóng góp vào ΔmAP toàn Ext-2 |
|---|---:|---:|---:|---:|
| Hạng 1 đúng | 9.952 | +2,004 | 8.224 | +0,905 |
| Hạng 1 sai, có ảnh đúng trong top 64 | 2.743 | +2,602 | 3.049 | +2,094 |
| Cả top 64 đều sai | 1.484 | +0,195 | 1.421 | +0,057 |

Khi phân nhóm hậu nghiệm, tạm bỏ đúng ảnh nguồn của sketch để kiểm tra khả năng tìm một ảnh khác cùng lớp. Mọi điểm KD-SBIR trong hai bảng dùng đầy đủ gallery gốc, gồm 17.100 và 12.552 ảnh. Khi top 1 sai nhưng top 64 chứa ảnh đúng, mức tăng trung bình bên trong nhóm là 13,45 điểm AP trên Ext-1 và 8,72 trên Ext-2. Phân nhóm này cho biết mức tăng xuất hiện ở những sketch nào. Nó chưa xác định điểm của ảnh nào được 64-NN sử dụng để cải thiện thứ hạng. Hai split đều thuộc Sketchy.

Mã đo ở commit `413e6dd`. Hai tệp JSON ghi SHA-256 của script, evaluator và tensor. Gói ZIP giữ thứ tự gallery, ID sketch, ID ảnh nguồn, nhóm và hai metric KD cho từng sketch của cả ba phép đo. [Mã nguồn](gain_budget.py) · [Ext-1](gain-budget-sketchy_1.json) · [Ext-2](gain-budget-sketchy_2.json) · [Dữ liệu từng sketch](gain-budget-per-query.zip)

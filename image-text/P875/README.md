# P875 · Hiệu ứng CLS và patch có đảo dấu xuyên miền?

[Thiết kế](plan.md) · [Điểm và khoảng tin cậy](effects.csv) · [Kiểm tra](manifest.json). Mẫu P871 trên 1.000 và 840 sketch, mọi ảnh và bản trùng. Mỗi cặp ghi sketch trước. A là hiệu logit N50 trừ cut, B là N49 trừ cut. Điểm là cosine của hai hiệu sau khi trừ tâm trên từ. Không fusion. Dùng nhãn để chấm và đo biên sau suy luận. Khoảng tin cậy ghép cụm lớp 10.000 seed 42.

|Cặp|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|P376|76,238|74,810|
|AA|23,540|33,890|
|BB|18,586|28,047|
|AB|6,877|12,007|
|Đảo dấu AB|4,846|6,138|
|BA|4,104|5,514|
|Đảo dấu BA|6,647|8,516|

Không đạt điều kiện đảo dấu trên cả hai chiều. Đổi dấu AB làm mAP đổi −2,03 [−5,34, 1,02] / −5,87 [−13,83, 1,06]. BA đổi +2,54 [0,05, 5,44] / +3,00 [−2,00, 8,76]. Tín hiệu đối nghịch trong mỗi head ở P874 chưa dự đoán được dấu khi ghép hai miền. Không dùng từng cặp riêng để đề xuất phương pháp. Đối chứng P873 sai khác dưới 0,000016 mAP. KD và cosine sau phân tích Cholesky kiểm tra trong 1,8×10⁻⁷ trên các điểm kiểm tra.

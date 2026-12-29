# P871–872 · CLS tự đọc và sự phụ thuộc vào từ điển

[Thiết kế](plan.md) · [72 cấu hình mỗi tập](cells.csv) · [CI](effects.csv) · [Kiểm tra](manifest.json). Chẩn đoán trên 1.000/840 sketch, 17.100/12.552 photo, drawing ở cả hai miền. Hai ngân hàng riêng. Đầu ra N50 dựng lại từ g, M và C sai khác dưới 2,61×10⁻⁷. Đối chứng P867 lệch dưới 0,00045 mAP và tối đa 0,193 điểm AP từng sketch. KD kiểm tra trên 2 hàng mỗi tập. CI ghép cụm lớp 10.000 seed 42.

|Tương tác 32.875 trừ 601, điểm mAP|Ext‑1|Ext‑2|
|---|---:|---:|
|Bỏ gC|+1,669 [0,871, 2,478]|+3,186 [0,802, 5,982]|
|Bù gM|+0,914 [−0,252, 2,159]|+0,928 [−1,509, 3,203]|
|Bỏ trừ bù|+0,755 [−0,431, 1,888]|+2,258 [−0,422, 6,039]|
|Bỏ cạnh sau đổi query|+2,844 [1,709, 4,082]|+2,761 [0,353, 5,258]|

Bỏ cạnh có tương tác dương với từ điển qua cả hai thứ tự. Chênh giữa hai hạng chưa loại 0, chưa xác định hạng chính. Khi giữ photo DD, bỏ gC riêng ở sketch đạt 75,743 / 76,037 so với N49 76,238 / 74,810 và DD 76,423 / 74,508. Không chọn riêng từng tập.

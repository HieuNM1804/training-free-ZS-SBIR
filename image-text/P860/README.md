# P860 · Dịch logit chung và phân biệt giữa lớp

[Thiết kế](plan.md) · [Kết quả](results.csv) · [Mã](p860.py)

Hậu kiểm có nhãn, chọn hai cặp từ P858 trên 601 tên. Với q là xác suất sketch của từ đang đổi, p xác suất trên photo và S là dot gốc, dịch một logit thêm d cho điểm `(S+q expm1(d) p)/(1+q expm1(d))`. Đặt b là dịch chung đo ở nửa nguồn còn lại, cân bằng hai lớp. Chia thay đổi AP theo trung bình hai thứ tự thêm b và d−b. CI ghép theo nguồn 10.000 lần seed 42 với b cố định. Đây là phân rã theo quy ước đã chọn. Không dùng b, nhãn hoặc nhóm nguồn ở suy luận.

|Lớp|Δ AP|Chung|Riêng theo sketch [CI]|
|---|---:|---:|---:|
|parrot|+2,633|+2,210|+0,423 [0,026, 0,847]|
|chicken|−0,784|−0,846|+0,062 [−0,109, 0,249]|
|window|+7,266|+6,352|+0,915 [−0,032, 1,844]|
|door|−7,003|−6,342|−0,661 [−1,507, 0,133]|

Tổng 1.176 / 1.132 truy vấn. Lệch AP tối đa với P857 dưới 0,000030 điểm. Sai số tối đa khi dựng lại dot 3,8e−7, AP dưới 0,00048 điểm. Cả hai cặp qua tiêu chí mô tả của P860. Chưa suy rộng sang toàn từ điển. Chạy build.py, setup.py từ P852 trên cache P630, rồi resume.py và report.py từ P860.

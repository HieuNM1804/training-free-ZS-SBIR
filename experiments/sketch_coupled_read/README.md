# P497 · Buộc các head đọc cùng vị trí trước MLP

Trên 1.000 / 840 sketch và toàn gallery. Bootstrap ghép cặp theo lớp 10.000 lượt seed 42.

|Cấu hình|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76.4229|74.5081|
|coupled|76.6284|74.4430|
|perm|76.7094|74.4556|
|mean|76.6472|74.1204|
|no_mlp|76.2240|73.7693|
|natural|76.2383|74.8097|
|reflected|76.0557|74.4279|

Δ so với tráo vị trí [trung bình / dưới / trên] -0.0809 / -0.1517 / -0.0118 và -0.0126 / -0.1929 / 0.1672. So với DD 0.2055 / 0.056 / 0.3584 và -0.065 / -0.5286 / 0.3127. Trị tuyệt đối sai lệch lớn nhất khi tái tạo DD dưới 9e−7. Xem scores.csv và checks.json.

Chạy start.py couple497a, sau khi có encoded.json chạy run.py launch rồi run.py check và report.py với cache P308, P350 và P351. Phép so DD dùng lại feature P351 để tránh lệch làm tròn. Mọi inference sketch nhận một đầu vào RGB.

Loại vì không đạt +1,5 đồng thời.

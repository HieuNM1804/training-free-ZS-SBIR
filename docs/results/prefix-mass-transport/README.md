# Tách độ tin cậy ban đầu khỏi thay đổi do thông điệp patch

[Thay mọi dãy xác suất bằng một dãy chung](../reference-rank-spectrum/README.md) giúp tỷ lệ thắng trong lớp ở pilot, nhưng làm giảm mAP của WG. [Phép tách đường truyền](../photo-preference-depth/paths.md) cho thấy chính thông điệp patch cuối làm dãy xác suất của photo được chọn tập trung hơn. Có thể dãy cuối mang cả sự thiếu chắc chắn từ trước khi có thông điệp và thay đổi do thông điệp riêng từng ảnh. Phép thử này đặt lại thành phần trước bằng mốc seen và giữ một mô hình của sự thay đổi.

## Từ xác suất từ sang số từ được ủng hộ

Gọi p₁ ≥ … ≥ pᵥ là các xác suất đã sắp của cùng một photo, V = 601, pᵥ₊₁ = 0. Theo [Jankowski và Wellner, công thức 1.1–1.2](https://arxiv.org/pdf/0910.3221), dùng cách đánh số từ 1,

```text
aₖ = k(pₖ − pₖ₊₁)                 pᵣ = Σₖ≥ᵣ aₖ / k
```

Mỗi aₖ không âm, tổng bằng 1. Có thể tạo một từ bằng cách rút K theo a rồi chọn đều trong K từ đứng đầu. Nếu p = (40%, 40%, 10%, 10%) thì a đặt 60% ở K = 2 và 40% ở K = 4. Đây là biểu diễn chính xác của phân bố, không phải phép chọn một K hay lấy mẫu. Gọi r(w) là thứ tự từ ở đầu ra cuối của photo. Với sketch có xác suất q(w), độ trùng W chính là kỳ vọng theo K của Σᵣ₍w₎≤ₖ q(w) / K.

## Giữ chuyển đổi của từng ảnh, thay phân bố đầu vào

- Đối với một photo, lấy a từ dãy ở góc 00 và b ở góc 11 của [phép tách đường](../photo-preference-depth/paths.md). Nhánh WG sử dụng góc 11 có phản chiếu. Đối chứng B1 nhân trùng từ dùng góc 11 của CLS gốc.
- Gọi A, B là các tổng tích lũy của a và b. Ghép hai phân bố qua cùng phân vị u trong [0,1]. Khối lượng giữa hai độ dài k và j bằng độ dài giao của (Aₖ₋₁,Aₖ] và (Bⱼ₋₁,Bⱼ]. Đây là phép ghép đơn điệu một chiều, liên hệ với [công thức phân vị ở ICML 2019](https://proceedings.mlr.press/v97/liutkus19a/liutkus19a.pdf). Tính trực tiếp trên các khoảng rời rạc, không giải lặp.
- Chia từng hàng có khối lượng dương cho aₖ để có xác suất chuyển T(j|k). Tổng Σₖ aₖ T(j|k) khôi phục đúng bⱼ. Thay a bằng h là trung bình các a trên 4.096 photo seen cố định. Nếu một hàng nguồn có khối lượng bằng 0, bỏ xác suất của **độ dài đó** trong h cho ảnh này rồi chuẩn hóa lại. Giữ mọi ảnh gốc. Khi h không có giao với miền hỗ trợ, dùng lại a.
- Tính b*ⱼ = Σₖ hₖ T(j|k), đổi b* về xác suất rồi gán theo thứ tự từ cuối. Không thể đảo thứ tự vì p*ᵣ − p*ᵣ₊₁ = b*ᵣ / r ≥ 0. Hai từ có thể trở thành đồng điểm. Chỉ thay phân bố của photo trong W.

Ghép cùng phân vị là một **giả định**. Không xác định được ánh xạ thật chỉ từ a và b. Đối chứng ngược ghép u với 1 − u. Nó cũng tái tạo hai phân bố biên. Ghép độc lập cho mọi hàng T(j|k) = bⱼ, nên mọi h trả về đúng điểm cũ. Đối chứng theo hạng thực hiện cùng phép tính trực tiếp trên dãy p, sau đó sắp lại kết quả để không đảo thứ tự. Đối chứng dãy chung dùng trung bình sau thông điệp của mốc seen.

Với một ánh xạ T cố định của chính photo, khoảng cách biến thiên toàn phần TV(b*,b) ≤ TV(h,a) do bất đẳng thức tam giác. Đó chỉ là giới hạn thay đổi của phân bố độ dài, không đảm bảo tối ưu AP. [Mã thực hiện](../../../tf_sbir/prefix_mass_transport.py) tính tích lũy bằng tìm vị trí các biên B trong A, không dựng bảng 601 × 601 cho mỗi ảnh. [Kiểm thử](../../../tests/test_prefix_mass_transport.py) đối chiếu với bảng đầy đủ, ảnh có hạng hòa, trường hợp không có giao, phép ghép ngược và ảnh đưa vào một mình.

Điểm riêng được thử ở đây là áp dụng phép chuyển của thông điệp cuối lên độ dài nhóm từ từ một phân bố đầu vào chung. Hai thành phần toán học đều có tiền lệ. Giữ đúng thứ tự của tên từ cũng đã có trong [phép gán dãy chung](../reference-rank-spectrum/README.md). Cần thắng đối chứng vận chuyển trực tiếp trên hạng để chứng minh lợi ích riêng của biểu diễn theo độ dài.

## Kết quả pilot

Giữ WG làm nền chính. Mỗi ô là Ext-1 / Ext-2. Mốc trước là dãy seen trước thông điệp cuối. Dãy chung ở bảng dùng xác suất sau thông điệp. Đối chứng theo hạng dùng cùng mốc trước nhưng vận chuyển khối lượng ở các vị trí từ.

| Phương án | mAP | Thắng trong lớp (%) | Nguồn top 10 | Trượt lớp |
|---|---:|---:|---:|---:|
| WG ban đầu | 77,124 / 76,355 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| Dãy chung | 76,057 / 75,496 | 63,831 / 61,175 | 21 / 24 | 49 / 33 |
| Chuyển theo độ dài | 76,899 / 76,519 | 61,778 / 59,789 | 23 / 17 | 56 / 31 |
| Ghép ngược | 76,727 / 75,751 | 62,624 / 61,185 | 24 / 27 | 66 / 34 |
| Chuyển theo hạng | 76,893 / 76,522 | 61,689 / 59,678 | 22 / 17 | 56 / 32 |

**Không qua điều kiện mở rộng.** So với WG, mAP thay đổi −0,224 [−0,413, −0,044] / +0,164 [−0,611, 0,859] điểm. Tỷ lệ thắng trong lớp giảm 0,640 [−0,160, 1,574] / 0,914 [0,201, 1,799] điểm phần trăm. Số lượt tìm trúng nguồn giảm từ 44 xuống 40 trên hai pilot gộp. Ở B1 nhân W từ CLS gốc, chuyển theo độ dài cho mAP 73,592 / 72,658 so với 73,746 / 72,382 ban đầu. Tỷ lệ thắng trong lớp ở đối chứng này cũng giảm từ 60,932 / 60,745 xuống 60,659 / 59,717%.

So với **dãy chung**, chuyển theo độ dài tăng 0,842 / 1,023 điểm mAP nhưng mất 2,053 / 1,386 điểm phần trăm tỷ lệ thắng trong lớp. So với **chuyển theo hạng**, chênh lệch mAP chỉ +0,0056 [−0,0167, 0,0239] / −0,0034 [−0,1295, 0,1101]. Chênh lệch tỷ lệ thắng là +0,089 / +0,111 điểm phần trăm với hai khoảng chứa 0. Chưa chứng minh lợi ích riêng của cách biểu diễn mới. So với **ghép ngược**, ghép cùng phân vị đưa mAP lên nhưng làm giảm tỷ lệ thắng trên cả hai split. Hai phân bố biên không đủ để bảo đảm một cách ghép có lợi đồng thời cho cả hai mục tiêu.

### Kiểm tra phép chuyển

- Ở WG, TV trung bình giữa h và a là 0,432 / 0,452. Sau chuyển TV trung bình giữa b* và b còn 0,180 / 0,197. Bất đẳng thức được kiểm tra riêng mỗi ảnh.
- Có 1.122 / 810 dòng gặp ít nhất một độ dài không được hỗ trợ. Tỷ lệ khối lượng mốc nằm ngoài miền hỗ trợ trung bình trên toàn gallery khoảng 0,006% mỗi split, cực đại 0,610% / 0,849%. Sai số lớn nhất khi dùng lại a để tạo b dưới 2 × 10⁻¹⁵.
- Ở hai nhánh, bảng điểm riêng sau và dãy chung lặp lại [pilot trước](../reference-rank-spectrum/README.md). Chưa dùng TU cho phương án này.

## Tái lập

Hai T4 Kaggle, seed 42. Mỗi sketch và mỗi photo được xử lý độc lập trên ảnh gốc. Cùng 800 / 672 sketch và đủ 17.100 / 12.552 dòng gallery kể cả trùng. Khoảng 95% qua 5.000 lần lấy mẫu lại theo lớp. [Điều kiện đặt trước](../../../experiments/prefix_mass_transport/study.py) · [Ext-1](results/prefix-pilot-sketchy_1.json) · [Ext-2](results/prefix-pilot-sketchy_2.json)

```powershell
python -m pytest tests/test_prefix_mass_transport.py -q
python -m experiments.prefix_mass_transport.verify
```

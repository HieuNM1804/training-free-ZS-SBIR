# Thông điệp patch cuối tác động lên tên từ hay độ tin cậy?

[Đo qua 25 trạng thái](README.md) cho thấy A của nhóm photo hay được WG chọn giảm rõ ở attention 12. Giữa MLP 11 và attention 12, CLS nhận cả thông điệp từ chính nó, bias và thông điệp của 49 patch. Thay đổi quan sát được qua đầu đọc trực tiếp cũng chưa tính tác động của MLP khi nhận một đầu vào khác. Thí nghiệm này can thiệp ngay trong block cuối ở phía photo.

## Hai đường qua block 12

Cho c là CLS sau block 11 cộng phần tự chú ý và bias của attention 12. Giữ nguyên mọi trọng số softmax attention đã tính trên ảnh đầy đủ. Gọi m là tổng đóng góp 49 patch còn lại. F là LayerNorm rồi MLP trong block cuối. H là LayerNorm cuối, phép chiếu và chuẩn hóa L2.

```text
uₐᵦ = H(c + a d + F(c + b d))      a,b ∈ {0,1}
yₐᵦ = softmax(100 T uₐᵦ)
```

- Ở CLIP gốc, d = m. Ở đầu đọc WG đã khóa, d = m + δ, với δ là bước [phản chiếu](../layernorm-fiber/README.md) tính một lần từ chính ảnh đó. Ở điều kiện sau, thay d có thể thay cả tác động của phản chiếu. Không gán riêng tác động này cho patch thô.
- T là 601 hướng text photo. Khi a = 1, thông điệp đi thẳng vào tổng residual. Khi b = 1, MLP nhận thông điệp. Ở 00 vẫn còn toàn bộ thông tin ảnh đi qua 11 block trước, phần tự chú ý và bias. Các góc 10, 01 là hai phép đổi đường truyền nội bộ. Thao tác này không chỉnh softmax attention, không tạo ảnh khác.
- Giữ nguyên các photo top 10 của WG trong từng lớp và đo A của yₐᵦ so với cả lớp, riêng ở CLIP gốc và ở WG. Phép đo này có điều kiện theo danh sách đã chọn. Để đo thay đổi truy hồi thật, chấm lại toàn bộ gallery bằng cách thay **duy nhất** y của photo trong W. Giữ nguyên sketch, G và mọi mốc seen. Các lượt chấm dùng bốn phân bố ở đường phản chiếu.

Phép can thiệp kế thừa câu hỏi tách đường truyền từ [phân tích ảnh hưởng gián tiếp trong CLIP](https://arxiv.org/pdf/2406.04341) và [phép thử đường residual ở các patch](../photo-context-origin/README.md). Ở đây thay đầu đọc danh từ của CLS. Ảnh hưởng lên cách một sketch chọn trong nhiều photo là biến kết quả.

## Ba dự đoán trước khi chạy

1. Hơn một nửa độ giảm A của nhóm photo cố định so với lớp đến từ đường trực tiếp, ở cả hai đầu đọc.
2. Mở cả hai đường làm tăng mAP nhưng giảm tỷ lệ ảnh nguồn thắng một ảnh khác cùng lớp. Phần đổi thứ tự từ tạo hơn nửa mức tăng mAP, phần đổi dãy xác suất tạo hơn nửa mức giảm tỷ lệ thắng.
3. Khi mở hai đường, R với W gốc tăng và R với G giảm. Vẫn so hai bản vẽ khác nguồn ở cùng lớp.

## Tách thứ tự từ và dãy xác suất

Với mỗi cạnh A → B của hình vuông 00, 10, 01, 11, tạo thêm hai phân bố. BA xếp 601 từ theo B rồi điền 601 giá trị xác suất của A theo thứ tự giảm dần. AB làm ngược lại. Thứ tự chỉ số từ điển dùng để phân xử khi hòa. Mọi thao tác diễn ra trên chính một photo, không tra ảnh khác. Kiểm tra dãy xác suất đã sắp được giữ chính xác cho từng dòng. Tương tự [phép đổi thứ tự ở CLS](../word-order-transfer/README.md), tách thay đổi của một chỉ số J qua hai thứ tự thay thế.

```text
Tên  = [(J(BA) − J(A)) + (J(B) − J(AB))] / 2
Dãy  = [(J(AB) − J(A)) + (J(B) − J(BA))] / 2
```

Lấy trung bình hai cạnh song song để có đóng góp qua đường trực tiếp và qua MLP. Bốn số cộng đúng bằng J(11) − J(00). Các tương tác được chia đều ở từng bước và báo cáo riêng cho hai đường. Đây là quy ước phân bổ hai tầng. Cả 12 lượt cần thiết cho đẳng thức này dùng cùng k và β đã khóa. Chúng là đối chứng cơ chế, không phải danh sách ứng viên để chọn điểm cao nhất.

## Kết quả hai split đầy đủ

**Dự đoán 1 đạt.** Các số là A nhóm được chọn trừ trung bình lớp. Mỗi ô là Ext-1 / Ext-2.

| Đầu đọc | 00 | 10 | 01 | 11 | Đóng góp trực tiếp | Qua MLP |
|---|---:|---:|---:|---:|---:|---:|
| CLS gốc | −0,0097 / −0,0020 | −0,0600 / −0,0427 | −0,0083 / −0,0034 | −0,0738 / −0,0527 | −0,0579 / −0,0450 | −0,0062 / −0,0057 |
| Sau phản chiếu | −0,0097 / −0,0020 | −0,0600 / −0,0426 | −0,0066 / −0,0057 | −0,0758 / −0,0507 | −0,0597 / −0,0428 | −0,0064 / −0,0059 |

Đường trực tiếp chiếm 90,3% / 88,7% mức giảm trên CLS gốc và 90,3% / 87,9% sau phản chiếu. Bốn khoảng 95% của hiệu giữa đóng góp trực tiếp và nửa tổng đều âm. Bốn khoảng riêng của MLP đều chứa 0. Đây là hiệu **có điều kiện theo danh sách WG**. Không kết luận rằng mọi photo đều đổi A theo cùng hướng.

### Phép can thiệp thực sự lên truy hồi

| Điều kiện | mAP | Thắng trong lớp (%) | Nguồn ở top 10 toàn gallery | Trượt lớp trong top K | R lặp trong lớp |
|---|---:|---:|---:|---:|---:|
| 00 | 73,179 / 72,682 | 60,310 / 61,536 | 287 / 400 | 1.141 / 609 | 0,358 / 0,296 |
| 10 | 76,957 / 75,589 | 62,286 / 60,891 | 450 / 481 | 1.182 / 703 | 0,220 / 0,190 |
| 01 | 71,002 / 68,702 | 60,554 / 60,221 | 289 / 315 | 831 / 348 | 0,401 / 0,318 |
| 11 | 76,964 / 75,498 | 61,925 / 60,892 | 417 / 494 | 1.166 / 710 | 0,236 / 0,196 |

**Dự đoán 2 chỉ đúng một phần.** Mở cả hai đường tăng mAP **3,785 [1,858, 5,796] / 2,816 [0,194, 5,938]** điểm. Tỷ lệ thắng trong lớp tăng 1,615 [−0,542, 3,893] điểm phần trăm trên Ext-1 và giảm 0,643 [−2,534, 1,335] trên Ext-2. Không đủ bằng chứng cho dấu chung của tác động này.

| Đóng góp khi đi từ 00 đến 11 | mAP (điểm) | Thắng trong lớp (điểm %) |
|---|---:|---:|
| Trực tiếp, tên | +6,903 / +4,788 | +2,539 / +1,628 |
| Trực tiếp, dãy | −2,033 / +0,064 | −0,865 / −1,615 |
| Qua MLP, tên | −1,617 / −2,609 | −0,719 / −0,793 |
| Qua MLP, dãy | +0,532 / +0,573 | +0,661 / +0,137 |
| Tổng đổi tên | +5,285 / +2,179 | +1,820 / +0,835 |
| Tổng đổi dãy | −1,501 / +0,637 | −0,205 / −1,478 |

Tổng tác động của đổi thứ tự từ lên mAP dương ở cả hai split với khoảng 95% [3,783, 6,903] / [0,573, 4,067]. Hiệu giữa đóng góp này và nửa tổng mAP có khoảng chứa 0 trên Ext-2. Đổi dãy có tác động mAP trái dấu. Độ tương tác của hai đường, J(11) − J(10) − J(01) + J(00), là +2,184 [0,867, 3,445] / +3,890 [−1,076, 10,050] điểm mAP. Vì thế không thể dùng hiệu khi chỉ mở MLP ở 00 để dự báo tác động của MLP khi đã mở đường trực tiếp. Điều kiện 10 gần như hòa 11 về mAP.

**Dự đoán 3 sai.** Mở thông điệp tăng R với W 0,024 / 0,020 nhưng cả hai khoảng chứa 0. R với G cũng **tăng** 0,106 [0,064, 0,160] / 0,060 [0,037, 0,086]. Dù A của nhóm được chọn ở 11 giảm mạnh, mức tự lặp của danh sách giảm 0,122 [0,071, 0,171] / 0,100 [0,057, 0,145]. Đổi dãy đóng góp −0,102 / −0,073 vào hiệu này. Có thể đồng thời tập trung xác suất vào ít từ hơn ở từng photo và phân tán lựa chọn giữa nhiều photo hơn khi xét các bản vẽ khác nguồn. Hai thước đo có đối tượng khác nhau.

### Vị trí nào thay đổi?

Dùng hạng trung bình nếu hòa. Mở hai đường giúp 314 / 332 sketch có nguồn vào top 10 toàn gallery và làm 184 / 238 sketch mất vị trí này. Khi chỉ xếp trong lớp, có 482 → 582 và 576 → 642 lượt trúng. Dùng u = (hạng nguồn trong lớp − 1)/(số photo trong lớp − 1). Tỷ lệ thắng là 1 − u, bằng tích phân của chỉ báo u ≤ t khi t đi từ 0 đến 1. [Tách tích phân](../../../experiments/photo_preference_depth/ranks.py) thành ba đoạn để mô tả khác biệt giữa top đầu và toàn bảng sau khi quan sát hai chỉ số trái chiều trên Ext-2.

| Đoạn ngưỡng t | Đóng góp vào thay đổi tỷ lệ thắng (điểm %) | Riêng tác động đổi dãy (điểm %) |
|---|---:|---:|
| 0–10% | +0,205 / +0,048 | +0,077 / −0,001 |
| 10–50% | +1,123 / −0,129 | +0,054 / −0,759 |
| 50–100% | +0,288 / −0,562 | −0,336 / −0,718 |

Trên Ext-2 phần thiệt chủ yếu nằm ở nửa sau, riêng tác động của dãy ở hai đoạn cuối có khoảng [−1,381, −0,111] và [−1,215, −0,253]. Ext-1 không lặp lại cả hai dấu này. Khoảng của tổng tác động nửa sau đều chứa 0. Không suy ra rằng chỉ cần làm mềm phân bố là đồng thời tăng mAP và khả năng phân biệt từng vật thể. [Đối chứng dùng dãy chung từ mốc seen](../reference-rank-spectrum/README.md) kiểm tra giả thuyết liên quan này.

## Tái lập

T4 Kaggle, seed 42, 14.179 / 12.694 sketch và 17.100 / 12.552 photo chuẩn, giữ cả dòng trùng. mAP@all / mAP@200 và P@100 / P@200. Cùng [phạm vi và mốc seen](README.md) với lượt đo độ sâu. Các khoảng dùng 5.000 lượt lấy mẫu lại theo lớp, tính lại từng tỷ số theo đúng trọng số. Phép đọc của góc 11 được kiểm tra ở từng photo với sai số xác suất dưới 0,0001. Tổng hợp ở máy local dùng float64 trước khi kiểm tra đẳng thức đến 10⁻¹⁰. Bản đầu của phép kiểm tra dùng trung bình float32, sai khác làm tròn tới 0,00000382 điểm ở Ext-2. Chỉ sửa độ chính xác khi tổng hợp, giữ nguyên dữ liệu và điểm GPU.

[Thiết kế](../../../experiments/photo_preference_depth/paths.py) · [Mã đổi đường](../../../tf_sbir/photo_preference_paths.py) · [Ext-1](results/paths-sketchy_1.json) · [Ext-2](results/paths-sketchy_2.json)

```powershell
python -m pytest tests/test_photo_preference_paths.py -q
python -m experiments.photo_preference_depth.verify_paths
python -m experiments.photo_preference_depth.ranks
```

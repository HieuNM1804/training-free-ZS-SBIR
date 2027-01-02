# Gán trọng số từ patch có cần thiết?

**Hậu kiểm có nhãn.** Giữ 64 đề cử FP. Mỗi cách chọn một từ hoặc giữ P376 theo AP trên A, chấm B rồi đảo.

|mAP|Ext-1|Ext-2|
|---|---:|---:|
|P376|76,47|74,68|
|Thay xác suất theo FP|82,53|80,99|
|Bằng từ đầu Q|84,51|85,67|
|Cực đại patch|86,49|85,71|
|Tráo trọng số patch|84,79|86,33|
|Chỉ dùng từ được chọn hoặc giữ P376|92,79|93,14|

**Dừng.** Patch so mức từ đầu Q +1,98 [0,95, 3,23] / +0,03 [−1,64, 1,14]. Giữ lựa chọn của bản patch, Δ +2,87 / +2,01. Giữ lựa chọn của bản từ đầu Q, Δ +0,50 / −1,73.

[Khóa](PATCH_NAME_WEIGHT_PROTOCOL.md) · [A100 97c8e33d](patchstudy/patch_name_weight.py) · [1](patchstudy/patch_name_weight_1.json) · [2](patchstudy/patch_name_weight_2.json)

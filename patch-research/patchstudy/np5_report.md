# NP và 5 patch attention trên Sketchy

CLIP ViT-B/32 đóng băng. Ext-1 có 14.179 sketch và 17.100 ảnh. Ext-2 có 12.694 sketch và 12.552 ảnh. Mỗi truy vấn được mã hóa độc lập. Không dùng nhãn khi chọn patch.

NP dùng CLS sau block 11, FP dùng CLS khởi tạo. Xếp 49 patch theo attention trung bình 12 head. Với mỗi photo, gộp đều cosine toàn ảnh và cosine cao nhất trong 5 patch, trừ hàng ghi trung bình.

|Sketch|Photo|Gộp 5 patch do|Ext-1 mAP|Ext-2 mAP@200|
|---|---|---|---:|---:|
|NP|NP|Không dùng|63.739|62.153|
|NP|NP|Trung bình NP|63.130|59.873|
|NP|NP|Max NP|66.185|63.478|
|NP|NP|Max FP|66.916|65.036|
|NP|FP|Không dùng|66.661|62.164|
|NP|FP|Max NP|68.782|64.035|
|NP|FP|Max FP|69.481|65.489|
|FP|FP|Không dùng|69.159|64.692|
|FP|FP|Max NP|69.682|65.032|
|FP|FP|Max FP|70.220|66.228|

## Chênh lệch giữa hai cấu hình

Bootstrap theo lớp 10.000 lần, seed 42, ghép cặp trên cùng truy vấn. Mã lần lượt ghi cách đọc sketch, photo và cách gộp kèm nguồn chọn patch.

- Ext-1  `NP_NP_maxNP` trừ `NP_NP`  +2.446 điểm, CI 95% [0.999, 3.880].
- Ext-1  `NP_NP_maxNP` trừ `FP_FP`  -2.974 điểm, CI 95% [-4.816, -1.316].
- Ext-1  `NP_NP_maxNP` trừ `FP_FP_maxFP`  -4.034 điểm, CI 95% [-6.059, -2.183].
- Ext-1  `NP_NP_maxNP` trừ `NP_NP_meanNP`  +3.055 điểm, CI 95% [1.989, 4.146].
- Ext-1  `NP_NP_maxFP` trừ `NP_NP_maxNP`  +0.731 điểm, CI 95% [0.332, 1.153].
- Ext-1  `FP_FP_maxNP` trừ `FP_FP_maxFP`  -0.538 điểm, CI 95% [-0.870, -0.219].
- Ext-2  `NP_NP_maxNP` trừ `NP_NP`  +1.325 điểm, CI 95% [-0.160, 2.861].
- Ext-2  `NP_NP_maxNP` trừ `FP_FP`  -1.214 điểm, CI 95% [-3.882, 1.082].
- Ext-2  `NP_NP_maxNP` trừ `FP_FP_maxFP`  -2.751 điểm, CI 95% [-5.653, -0.238].
- Ext-2  `NP_NP_maxNP` trừ `NP_NP_meanNP`  +3.605 điểm, CI 95% [1.373, 6.128].
- Ext-2  `NP_NP_maxFP` trừ `NP_NP_maxNP`  +1.559 điểm, CI 95% [0.603, 2.862].
- Ext-2  `FP_FP_maxNP` trừ `FP_FP_maxFP`  -1.196 điểm, CI 95% [-2.312, -0.358].

Số patch trùng trung bình giữa NP và FP trên Ext-1 và Ext-2 lần lượt là 3.337/5 và 3.350/5.

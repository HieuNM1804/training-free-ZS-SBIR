# Self-self attention trước FP

**Dừng.** FP 69,16 / 64,69. Mỗi ô ghi mAP Ext-1 / Ext-2. Cột cuối giữ đường chéo, chia đều phần còn lại ở cả hai ảnh.

| A | Sketch | Photo | Cả hai | Đối chứng |
|---|---:|---:|---:|---:|
|QK|59,03 / 53,76|64,59 / 63,29|52,85 / 49,61|41,42 / 44,23|
|QQ|66,47 / 61,85|69,25 / 65,22|66,34 / 61,91|60,14 / 57,99|
|KK|64,73 / 60,31|69,03 / 65,41|64,33 / 60,26|57,64 / 56,54|
|VV|68,47 / 63,70|69,08 / 64,85|68,36 / 63,76|62,71 / 60,17|
|(QQ+KK)/2|65,72 / 61,17|69,24 / 65,34|65,56 / 61,18|59,10 / 57,35|

VV hai phía hơn đối chứng 5,64 / 3,59, kém FP 0,80 / 0,93. Mọi self-self riêng sketch làm giảm mAP. Riêng photo, CI95 của Δ đều chứa 0.

[Thiết kế](SELF_SELF_PROTOCOL.md) · [Mã hóa](patchstudy/self_encode.py) · [Chấm 858e6ab4](patchstudy/self_grade.py) · [Ext-1](patchstudy/self_grade_1.json) · [Ext-2](patchstudy/self_grade_2.json) · [P148](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/63933de3/docs/results/visual-study/P148/metrics.csv) · [SCLIP cũ](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/6842a728/docs/results/correlative-readout-v1/comparison.json)

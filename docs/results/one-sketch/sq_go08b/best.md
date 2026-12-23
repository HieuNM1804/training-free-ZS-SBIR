# B1, z, Z — prompt tốt nhất từng lớp trên Sketchy Ext-1

40 sketch thuộc 40 ảnh nguồn mỗi lớp × 25 lớp, gallery 17.100 ảnh. AP tính theo % trên toàn gallery. Cột cuối mỗi ô là mức tăng so với prompt gốc, theo điểm phần trăm. Chọn theo nhãn ở bộ chấm chỉ để phân tích. Không dùng bảng này để suy luận SBIR.

Cặp viết theo thứ tự **sketch : photo**. Bắt đầu bằng `a drawing of a {word}` và `a photo of the {word}`, rồi thêm hậu tố dưới đây. `{word}` chạy trên toàn bộ từ điển tương ứng, không thay bằng nhãn lớp.

- `short` → `.`
- `shape` → `, showing the outline, proportions and arrangement of its parts.`
- `plain` → `, as it appears in this particular image shown right here.`
- `ink` → `, drawn in black lines on a white background.`
- `light` → `, with the whole subject visible in natural light.`

## Cao nhất trong 16 cặp khi chấm trên cả 40 sketch (oracle)

| Lớp | B1 | z | Z |
|---|---|---|---|
| airplane | ink:short · 81.54 (+1.02) | ink:short · 82.54 (+0.32) | short:short · 83.18 (+0.00) |
| bell | ink:shape · 35.72 (+9.43) | ink:shape · 59.61 (+8.54) | ink:shape · 64.49 (+3.50) |
| butterfly | shape:plain · 53.99 (+3.19) | shape:short · 63.61 (+4.62) | shape:plain · 56.79 (+5.51) |
| camel | shape:plain · 62.13 (+3.28) | short:shape · 69.42 (+0.58) | short:shape · 68.66 (+3.60) |
| chicken | plain:light · 67.78 (+2.99) | ink:light · 73.52 (+0.82) | short:light · 75.29 (+2.06) |
| cup | plain:shape · 82.84 (+1.92) | plain:plain · 89.50 (+2.49) | shape:shape · 86.50 (+5.53) |
| deer | plain:short · 84.69 (+0.51) | plain:short · 88.78 (+2.22) | plain:short · 90.30 (+2.53) |
| harp | shape:plain · 67.58 (+15.97) | short:plain · 78.31 (+4.11) | short:plain · 66.85 (+6.22) |
| horse | short:plain · 92.15 (+0.66) | short:plain · 94.73 (+2.00) | ink:plain · 92.96 (+6.64) |
| parrot | ink:shape · 83.87 (+10.14) | ink:short · 93.08 (+1.23) | ink:short · 85.98 (+0.87) |
| pineapple | plain:short · 90.05 (+1.32) | plain:plain · 94.42 (+3.08) | plain:plain · 93.46 (+3.32) |
| ray | short:light · 35.17 (+2.48) | shape:light · 30.20 (+10.73) | shape:light · 46.55 (+16.24) |
| rifle | shape:plain · 72.36 (+4.22) | shape:plain · 80.27 (+1.24) | ink:plain · 77.01 (+2.11) |
| scissors | plain:plain · 88.86 (+1.48) | plain:plain · 86.66 (+2.43) | plain:plain · 86.56 (+2.55) |
| snail | ink:plain · 75.09 (+12.84) | plain:light · 84.24 (+2.91) | plain:plain · 84.08 (+3.74) |
| squirrel | ink:shape · 74.43 (+8.22) | ink:shape · 85.25 (+3.82) | shape:plain · 78.63 (+3.82) |
| swan | shape:short · 93.77 (+1.83) | shape:shape · 92.30 (+4.84) | shape:shape · 84.75 (+3.70) |
| tank | ink:plain · 83.57 (+4.01) | ink:plain · 92.15 (+6.93) | ink:light · 91.69 (+5.69) |
| teddy_bear | ink:short · 95.63 (+1.88) | plain:light · 95.96 (+2.12) | ink:light · 93.82 (+5.52) |
| tree | plain:plain · 67.44 (+4.51) | plain:plain · 74.53 (+1.73) | ink:shape · 65.33 (+6.07) |
| umbrella | plain:short · 71.72 (+0.73) | short:short · 80.46 (+0.00) | plain:short · 72.51 (+0.00) |
| volcano | plain:short · 46.00 (+1.10) | shape:shape · 83.38 (+6.20) | shape:shape · 83.59 (+5.33) |
| wheelchair | short:shape · 92.45 (+0.81) | shape:plain · 94.17 (+0.59) | shape:shape · 92.21 (+1.62) |
| windmill | short:plain · 30.99 (+6.98) | short:shape · 53.51 (+6.32) | short:shape · 65.28 (+10.37) |
| wine_bottle | short:plain · 86.01 (+0.23) | short:shape · 89.17 (+1.13) | shape:shape · 89.11 (+2.98) |

## Chọn theo 20 sketch đầu, chấm 20 sketch còn lại

| Lớp | B1 | z | Z |
|---|---|---|---|
| airplane | ink:short · 81.83 (+1.22) | short:short · 82.72 (+0.00) | short:short · 84.02 (+0.00) |
| bell | ink:shape · 34.67 (+10.45) | ink:shape · 60.17 (+9.79) | ink:shape · 64.90 (+3.72) |
| butterfly | shape:light · 59.41 (+3.83) | shape:short · 69.77 (+4.10) | shape:plain · 62.76 (+7.26) |
| camel | shape:short · 57.42 (+0.34) | plain:short · 65.83 (-2.24) | plain:light · 61.30 (-0.76) |
| chicken | plain:light · 59.38 (+2.13) | ink:light · 62.44 (-1.86) | short:light · 66.83 (+2.72) |
| cup | plain:plain · 78.20 (+1.70) | plain:plain · 87.93 (+3.44) | plain:shape · 85.13 (+6.62) |
| deer | plain:short · 84.95 (+0.76) | plain:short · 89.70 (+3.15) | plain:short · 91.52 (+3.06) |
| harp | shape:plain · 54.26 (+19.22) | short:plain · 68.56 (+5.16) | ink:plain · 51.36 (+4.01) |
| horse | short:plain · 90.59 (+0.72) | short:plain · 93.73 (+2.22) | ink:plain · 91.39 (+7.40) |
| parrot | ink:shape · 81.84 (+7.14) | ink:short · 92.10 (+1.05) | shape:short · 81.44 (-3.14) |
| pineapple | plain:short · 93.38 (+0.72) | plain:shape · 95.43 (+1.99) | plain:shape · 94.16 (+2.00) |
| ray | short:light · 40.81 (+2.48) | shape:plain · 32.14 (+12.01) | shape:plain · 48.72 (+17.53) |
| rifle | shape:short · 64.57 (+4.75) | shape:plain · 74.65 (+1.52) | shape:shape · 70.37 (+0.79) |
| scissors | plain:plain · 85.23 (+1.83) | plain:plain · 82.40 (+2.53) | plain:plain · 81.71 (+1.62) |
| snail | ink:plain · 73.35 (+13.81) | plain:light · 87.19 (+1.49) | plain:plain · 88.08 (+3.84) |
| squirrel | ink:shape · 71.55 (+9.15) | shape:shape · 81.07 (-1.54) | shape:shape · 77.08 (+2.98) |
| swan | shape:short · 94.41 (+0.31) | shape:shape · 93.53 (+2.98) | shape:shape · 87.98 (+2.55) |
| tank | ink:plain · 76.79 (+3.72) | ink:plain · 86.69 (+7.62) | ink:plain · 86.50 (+7.02) |
| teddy_bear | ink:short · 96.14 (+0.71) | plain:plain · 95.40 (+1.34) | ink:light · 95.14 (+4.43) |
| tree | short:plain · 59.18 (+3.95) | plain:plain · 67.87 (+2.11) | ink:shape · 57.38 (+6.34) |
| umbrella | plain:short · 63.23 (+0.98) | plain:short · 74.94 (-0.64) | plain:short · 65.35 (-0.13) |
| volcano | short:light · 52.15 (+0.78) | shape:shape · 92.11 (+6.81) | shape:shape · 92.87 (+6.29) |
| wheelchair | plain:shape · 89.99 (+0.78) | shape:plain · 93.21 (+0.72) | shape:light · 90.37 (+2.03) |
| windmill | short:shape · 33.39 (+6.69) | short:shape · 63.49 (+9.38) | short:shape · 77.88 (+11.32) |
| wine_bottle | short:plain · 78.26 (-0.08) | short:plain · 80.65 (-0.43) | ink:shape · 80.14 (+1.35) |

B1: 601 từ Open Images, k=601, β=30. z: 601 từ và 32.520 mục CLIP còn lại, mỗi nhóm nhận một nửa tổng trọng số. Z: 32.875 mục CLIP. Cùng CLIP ViT-B/32 đóng băng. Tất cả phép chọn theo lớp đều làm sau khi chấm.

Tệp `class_winners.csv` có hai prompt đầy đủ, cặp đứng nhì, khoảng cách và kết quả 20/20. `all_pairs_by_class.csv` chứa cả 1.200 hàng. `fixed.csv` có kết quả chung từng cặp. `statistics.json` có CI bootstrap theo lớp.
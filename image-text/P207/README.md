# P207 · β trong LayerNorm cuối có thể đảo thứ hạng

Sketchy Ext-1 phát triển. 14.179 sketch, 17.100 photo giữ bản trùng. CLIP ViT-B/32 đóng băng, một cosine. Bootstrap ghép theo 25 lớp, 10.000 lượt. Cả 9 hàng đối chứng khớp P203 ở cả 4 chỉ số từng sketch.

| Cấu hình | mAP | mAP@200 |
|---|---:|---:|
|CLIP|30.161|42.341|
|FP|69.159|77.421|
|Qproj|70.186|78.325|
|P01|70.326|78.678|
|Psham|70.353|78.495|
|RFP|75.318|77.222|
|UFP|73.031|75.095|
|VisualCross|67.661|76.276|
|Best202|76.763|79.489|
|SketchOn|71.279|76.462|
|PhotoNoL|73.960|79.492|
|Reverse|69.251|78.249|
|NativeQOff|38.919|49.943|
|NativePOff|20.438|32.050|
|NativeOff|35.112|45.592|
|TextNative|52.005|66.184|
|TextQOff|57.944|67.712|
|TextPOff|34.518|61.243|
|TextOff|45.935|64.115|
|VisualPL|69.244|77.313|

|So sánh|Δ mAP [CI95]|Lớp tăng|Sửa|Hỏng|Vào 200|Ra 200|
|---|---:|---:|---:|---:|---:|---:|
|NativeQOff-CLIP|+8.759 [5.966, 11.543]|21|12005760384|3982727589|515777|306626|
|NativeQOff-NativeOff|+3.807 [2.187, 5.379]|21|5096489674|2209714047|329388|232606|
|TextQOff-TextNative|+5.939 [2.928, 9.121]|19|11108759755|5203808946|853618|790325|
|Best202-SketchOn|+5.484 [2.963, 8.362]|22|5657348101|1488705265|559316|455664|
|Best202-PhotoNoL|+2.803 [1.539, 4.128]|19|4271970532|2609034618|593038|579236|
|Best202-VisualCross|+9.102 [6.368, 12.009]|23|5403161789|3256535114|1038356|901256|
|Best202-Psham|+6.410 [4.031, 8.849]|23|4491410653|3268415964|1022330|958815|

Với h trước khi cộng d = βW ở sketch, Δp là hiệu hai photo đã chuẩn hóa. Một cặp đúng nghiêm ngặt đảo sai do β khi 0 < h·Δp < −d·Δp ở cosine trước làm tròn. Thành phần cộng độc lập với sketch ở tử số. Cặp KD bên trên dùng quy ước phá hòa của evaluator.

Tắt β riêng ở sketch qua đủ điều kiện trên CLIP gốc. Bác giả thuyết mạnh rằng mọi so sánh đều qua ngưỡng. Giữ β photo so với tắt cả hai giảm biên thô trên CLIP gốc. Tắt β sketch trên Best202 cũng giảm biên thô. TextNative sang TextQOff làm giảm cả biên và kết quả nhóm khó chung. Không kết luận β là nhiễu miền thuần túy hay đã sửa khả năng phân biệt cá thể.

Chỉ chẩn đoán trên Ext-1. Chưa có điểm chuyển giao. Xem plan.md, decision.json, factorial.json, paired.json và validation.json.

# P10 — Đổi câu phía ảnh: thứ tự từ hay trọng số?

Kaggle offline, CLIP ViT-B/32 đóng băng, Z 32.875 từ, 17.100 ảnh. Hai nhóm đã dùng trong nghiên cứu, không phải test mù. A–B–A khớp 6/6; từ chối hai ảnh đầu vào. Đã kiểm tra SHA và ID với measure.py. Không dùng TU. [Đăng ký trước](pilot10.md) · [Số liệu](sq_go10/contrasts.json) · [Kiểm tra](sq_go10/audit.json).

Sketch dùng câu ngắn. Z và plain dùng nguyên câu ngắn hoặc dài phía ảnh. rank giữ dãy trọng số câu ngắn rồi gán theo thứ tự từ câu dài; mass làm ngược lại. average lấy trung bình hai điểm gốc. AP và P theo %, số đúng vào/ra so Z trên mỗi sketch.

|Nhóm|Nhánh|mAP all|P100|mAP200|Đúng 200|Vào|Ra|
|---|---|---:|---:|---:|---:|---:|---:|
|09|CLIP|30.428|42.105|42.867|84.905|50.403|131.893|
|09|Z|77.799|83.498|83.991|166.395|0.000|0.000|
|09|plain|78.414|83.573|84.223|167.058|27.165|26.503|
|09|rank|78.356|83.515|84.090|166.625|12.160|11.930|
|09|mass|77.725|83.505|84.179|166.873|24.885|24.407|
|09|average|78.359|83.543|84.174|167.002|13.693|13.085|
|07r|CLIP|29.643|40.700|41.607|82.402|48.784|130.870|
|07r|Z|76.489|83.110|83.765|164.488|0.000|0.000|
|07r|plain|77.302|83.364|84.227|165.340|26.716|25.864|
|07r|rank|77.198|83.274|83.901|165.082|12.318|11.724|
|07r|mass|76.461|83.238|84.140|164.796|24.260|23.952|
|07r|average|77.160|83.338|83.999|165.154|13.358|12.692|

rank − mass (mAP, CI 95% bootstrap ghép theo 25 lớp, 10.000 lượt seed 42): +0,631 [0,096; 1,158] và +0,737 [0,261; 1,234] điểm. Tuy nhiên số đúng top 200 chênh −0,248 và +0,286. **Bác bỏ điều kiện đồng thời** đã đặt ra. Không kết luận chỉ thứ tự là đủ. plain − rank có CI cắt 0 ở cả hai nhóm. Chỉ chẩn đoán Z; không suy ra cơ chế cho B1 hay z.

Độ lệch AP tối đa khi chạy lại các nhánh cũ so P09 là 0,0079 điểm (Z), 0,0727 (fixed); so P07r 0,0041 (Z). Đã so theo ID, không tuyên bố khớp tuyệt đối giữa phiên bản. Thời gian chạy 183,73 s; trung bình 42,57 ms khứ hồi worker.

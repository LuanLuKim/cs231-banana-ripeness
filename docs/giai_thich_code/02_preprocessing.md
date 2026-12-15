# 02 · Từ ảnh gốc đến tập dữ liệu dùng chung

[Mục lục toàn bộ tài liệu](README.md)

[Mở preprocessing.ipynb](../../notebooks/preprocessing.ipynb). Cell được đếm từ **1**, tính cả cell Markdown. Cột **Dòng** đếm từ **1 trong từng cell**, giữ nguyên vị trí của cả dòng trống và chú thích. Các dòng nối tiếp một biểu thức được giải thích chung. Số liệu tiền xử lý lấy từ kết quả đã lưu. Bảng dưới đây đối chiếu các quyết định của nhóm với [khảo sát EDA](01_eda.md).

[Cách chọn ảnh và gán nhãn](#thu-thap) · [Quy tắc loại ảnh](#van-tay) · [Chia tập và chống rò rỉ](#chia-tap) · [Cách tạo mask](#tao-mask) · [Các cột manifest](#manifest) · [Số liệu làm sạch](#kiem-ke)

**Đơn vị dữ liệu thay đổi theo từng bước.** Ban đầu, mỗi hàng là một file ảnh có nhãn lấy từ thư mục. Khi phát hiện ảnh giống nhau, đơn vị so sánh là **cặp ảnh**. Khi chia tập, đơn vị phải được giữ nguyên là **nhóm ảnh liên quan**. Cuối cùng, mỗi hàng của `manifest.csv` lại là **một ảnh được giữ**. Vì vậy 198 cặp ở ngưỡng 10 bit, 192 ảnh bị loại và 4.546 nhóm là ba đại lượng có cách đếm riêng.

| Trạng thái | Số lượng trong lần chạy đã lưu |
|---|---:|
| File thuộc thư mục và nhãn hợp lệ, cũng là số ảnh đọc được | 6.274 |
| Ảnh bị loại ở bước lọc trùng | 192 |
| Ảnh còn lại, mỗi ảnh có một mask và một dòng manifest | 6.082 |
| Nhóm dùng để chia tập, nhóm lớn nhất có 12 ảnh | 4.546 |
| Quả BananaID còn ít nhất một ảnh, tất cả 1.959 ảnh còn lại đều nhận diện được ID | 490 |

<a id="bang-chung-eda"></a>

## EDA giải thích được những lựa chọn nào của nhóm?

Bảng này tập trung vào những quyết định phụ thuộc dữ liệu. Số đo sau khi chạy giúp kiểm tra tác động của cấu hình. Muốn kết luận một giá trị tốt hơn giá trị khác cần có kết quả đối chứng.

| Quyết định trong tiền xử lý | Bằng chứng và giới hạn |
|---|---|
| Gộp bốn mức chín và chia lại theo nhóm | [EDA ô 12–14](01_eda.md#o-12) ghi nhận 5 nhóm MD5 hiện diện ở nhiều tập gốc của GitHub. BananaImageBD và GitHub mỗi nguồn có 1 nhóm MD5 mang nhiều nhãn. Nhóm bỏ toàn bộ nhóm MD5 mâu thuẫn. Thứ tự hue ở ô 38 hỗ trợ ánh xạ A–D ở mức trung bình, chưa đảm bảo ranh giới lớp giữa các nguồn trùng nhau. |
| Chọn pHash-256 | [So sáu hash ở mục tiêu recall 95%](01_eda.md#chon-hash). pHash-256 có 48 lượt báo nhầm, pHash-64 có 60 trên 20.000 lượt. Tiêu chí lựa chọn là FPR ở mục tiêu này. |
| Lọc cùng nhãn ở 10 bit | [EDA ô 27](../../notebooks/eda_output/hash_compare/phash256_operating_thresholds.csv) phát hiện 2.383/2.400 bản sao không cắt viền và 0/400 bản cắt viền. Nâng lên 16 bit thêm 13 bản sao và giữ nguyên 2 lượt báo nhầm, nhưng nối thêm 27 cặp thật. Chọn 10 để giới hạn số cặp được xét khi xóa. Chưa có nhãn chuẩn cho mọi cặp để tối ưu ngưỡng. |
| Gom nhóm ở 24 bit và nối theo ID quả | [EDA ô 28](../../notebooks/eda_output/hash_compare/phash256_real_sweep.csv) cho 265 cặp khác MD5. So với 20 bit có thêm 20 cặp, gồm 3 cặp khác ID. Cả hai mốc chỉ nối trực tiếp 1/2.940 cặp cùng quả BananaID. Việc thêm ID có bằng chứng rõ, còn 24 là lựa chọn gom rộng hơn 20. |
| Giữ riêng BananaImageBD, phân tầng theo nhãn và nguồn | [Bảng EDA](../../notebooks/eda_output/so_sanh_dataset.csv) cho tỷ số lớp lớn nhất/nhỏ nhất 1,05 ở BD, 1,51 ở BananaID và 2,56 ở GitHub. BD là nguồn riêng có đủ bốn lớp khá cân bằng, còn 813 ảnh sau lọc. Đây là một cách thử chuyển miền. EDA chưa xếp hạng khoảng cách giữa các miền. |
| Tỷ lệ 70/15/15 và 20 phần | Ô 24 cho thấy tầng nhỏ nhất còn 198 ảnh. Mục tiêu 15% tương ứng khoảng 30 ảnh của tầng này, so với khoảng 20 nếu lấy 10%. Chia 20 phần cho phép ghép 14/3/3 phần theo nhóm. Ô 22 ghi nhận `mixed` thực tế 70,7% / 14,7% / 14,6%. Chưa có thí nghiệm so các tỷ lệ chia. |
| Đệm vuông trước khi đổi kích thước | [Kích thước BananaID](../../notebooks/eda_output/BananaID/size_summary.csv) là 384×256. Đệm giúp giữ tỷ lệ 3:2 khi đưa về khung vuông. Cách lặp pixel biên và cạnh 224 là lựa chọn triển khai. |
| Dùng kênh S để tách nền | Giả thuyết là nền trắng hoặc xám ít bão hòa hơn vỏ quả. [Điểm F theo nhãn ảnh](01_eda.md#fisher-hsv) không đo độ tách biệt giữa pixel quả và nền. Ô 42 cho phép xem đường viền. Để so S với kênh khác, cần chấm các mask trên cùng ảnh có vùng quả được đánh dấu. |
| Làm mờ và nhân elip 5×5, giữ vùng ≥10% vùng lớn nhất, chấp nhận 2–95% ảnh | Các mốc này giúp lọc nhiễu và phát hiện vùng bất thường. Ô 40 cho thấy 1/6.082 ảnh phải dùng toàn ảnh. Đây là số lần kích hoạt điều kiện diện tích. EDA chưa quét các mốc này hoặc đo IoU với mask chuẩn. |
| Kiểm tra hue với S > 60, V > 50 và ít nhất 8 pixel | EDA ô 9 dùng S > 0,25 và V > 0,2 trên thang 0–1, tương ứng 63,75 và 51 trên thang 0–255. Tiền xử lý áp ngưỡng gần đó trong mask. Số 8 là chặn mẫu quá ít. Các ngưỡng này chỉ phục vụ cột `hue` để kiểm tra sau xử lý, không quyết định mask, nhãn hay ảnh bị loại. |

## Cell 1–4 · Chỉ vị trí dữ liệu, cấu hình và thư viện

**Cell 1, dòng 1, 3–5 và 7–10.** Notebook chạy một lần để bốn mô hình dùng đúng cùng ảnh, nhãn và cách chia. Trên Kaggle cần gắn ba input, đặt đường dẫn rồi chạy các cell theo thứ tự. Bước Save Version → Output → New Dataset do người sử dụng thực hiện để chia sẻ kết quả. **Cell 2, dòng 1, 3 và 5** chỉ nơi lấy đường dẫn input và liên kết đến bảng đối chiếu với EDA.

### Cell 3 · Các thông số có thể đổi ở đầu notebook

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 3–7 | `DATASET_DIRS` là từ điển. Ba cặp ở dòng 4, 5, 6 liên kết tên logic BananaID, BananaImageBD, BananaRipeness_GitHub với ba thư mục gốc trên Kaggle. Tên logic theo từng ảnh vào bảng, vào tên PNG và vào điều kiện nhận diện quả hoặc chọn miền ngoài. |
| 8 | `OUTPUT_DIR` chỉ thư mục ghi dưới `/kaggle/working`. CSV và hai cây ảnh cùng chung gốc, nhờ đó có thể di chuyển cả bộ. |
| 10 | `IMAGE_SIZE=224` đặt cạnh ảnh và mask được lưu. Nhóm chọn một kích thước dùng chung với kích thước crop 224 của bộ trọng số ResNet18 ImageNet. SVM có thể thu nhỏ tiếp từ ảnh này. Tăng cạnh làm tăng dung lượng và chi phí xử lý theo diện tích. |
| 11 | `DUP_THR=10` cho phép khác tối đa 10 trong 256 bit pHash, kể cả đúng 10. Chỉ cạnh cùng nhãn mới đi vào cụm loại trùng. Ngưỡng cao hơn có thể khiến hai ảnh thật khác nhau mất một đại diện. |
| 12 | `GROUP_THR=24` cho phép khác đến 24 bit, kể cả khác nhãn. Ngưỡng rộng giúp giữ ảnh chụp gần giống ở cùng một tập. Tăng ngưỡng làm cụm dễ phình qua nhiều cạnh liên tiếp và làm phân tầng khó hơn. |
| 14 | `SWEEP_BITS=[4,6,8,10,12,16,20,24,28,32,40]` là các điểm khảo sát tác động của ngưỡng. Chương trình tạo bảng ở cả 11 giá trị. Hai ngưỡng vận hành ở dòng 11–12 do nhóm ấn định trước khi hàm chạy. |
| 15 | `EXTERNAL_DATASET="BananaImageBD"` xác định nguồn giữ riêng ở cách chia external. README của nhóm mô tả ảnh chụp điện thoại, nền và giống chuối khác, nên dùng nguồn này để đánh giá chuyển miền. Đổi tên nguồn làm thay đổi câu hỏi đánh giá. |
| 17 | `SPLIT_RATIO` đặt mục tiêu train 70%, val 15%, test 15%. Nhóm muốn có đủ ảnh học đồng thời dành khoảng chín trăm ảnh cho mỗi tập đánh giá khi trộn nguồn. Tỉ lệ thực phụ thuộc kích thước nhóm. Ở cách chia external, mẫu số chỉ gồm ảnh còn lại sau khi giữ riêng miền ngoài. |
| 18 | `SEED=42` cố định lần xáo trộn của bộ chia. Giá trị cụ thể là quy ước của nhóm. Cần cùng dữ liệu, thứ tự và môi trường tương thích để tái tạo cách chia. |
| 21–22 | Duyệt từng cặp `name, path`, kiểm tra chuỗi đường dẫn có giá trị và nêu tên nguồn nếu để trống. Đường dẫn gõ sai nhưng có chữ sẽ qua được bước này. Cell 10 mới kiểm tra thư mục có thật. |

Nhóm ghi lý do chọn 224, tỉ lệ và miền ngoài ở phần mô tả thí nghiệm. Kích thước crop 224 cũng được ghi trong mô tả trọng số ImageNet mà nhóm dùng. Việc chia thành 20 phần, dùng 5 fold CV, tỉ lệ diện tích mask và bộ lọc màu được đặt ở các hàm bên dưới. [README các notebook, mục 2, 3 và 10](../../notebooks/README.md) · [Torchvision ResNet18, IMAGENET1K_V1](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

### Cell 4 · Từng thư viện được gọi ở đâu

| Dòng | Tác dụng trong notebook |
|---|---|
| 4 | `hashlib` tính chuỗi MD5 của byte gốc tại cell 12. |
| 5 | `re` tạo biểu thức chính quy tách tên quả BananaID ở cell 6. |
| 6 | `Path` ghép đường dẫn, duyệt thư mục, đọc bytes và tạo thư mục cha. |
| 8 | `cv2` giải mã ảnh, chuyển hệ màu, tính DCT, thay kích thước, phân đoạn và ghi PNG. |
| 9 | `matplotlib.pyplot` với tên `plt` tạo figure và các ô vẽ cho lưới mask. |
| 10 | `numpy` với tên `np` biểu diễn ảnh, vân tay và các chỉ số bằng mảng, cho phép so sánh đồng thời nhiều bit hoặc pixel. |
| 11 | `pandas` với tên `pd` quản lý bảng theo ảnh, thống kê chéo và đọc/ghi CSV. |
| 12 | `delayed` mô tả một công việc cho một ảnh. `Parallel` phân các công việc tính vân tay hoặc ghi ảnh cho nhiều worker. |
| 13 | `ndimage` lấp lỗ trong mask. `sparse` tạo ma trận thưa và lấy phần tam giác trên của đồ thị gần nhau. |
| 14 | `connected_components` gán cùng ID cho mọi đỉnh có đường đi nối với nhau. |
| 15 | `StratifiedGroupKFold` giữ nhóm nguyên vẹn và cố gắng cân bằng tần suất từng tầng khi chia. |
| 16 | `NearestNeighbors` tìm ảnh train gần nhất để kiểm tra. `radius_neighbors_graph` tìm mọi cạnh nằm trong một bán kính để gom nhóm. |

<a id="thu-thap"></a>

## Cell 5–10 · Chuẩn hoá nhãn và thu thập đường dẫn

**Cell 5, dòng 1, 3, 5–18, 20, 22.** Sáu bước được định nghĩa ở cell 6–20 và thực thi ở cell 22. Cần lọc bản sao và nối quan hệ trước khi chia. Nếu hai góc chụp của cùng một quả nằm ở train và test, mô hình có thể nhận ra quả đã gặp. Hai nguồn ngoài BananaID thiếu ID quả, nên chỉ có bằng chứng từ vân tay để bảo vệ chúng.

### Cell 6 · Nhãn, tên quả và cách đọc PNG

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 6 | `CLASS_NAMES` giữ thứ tự Unripe, Half_Ripe, Ripe, Overripe. Chỉ số bắt đầu từ 0 nên lần lượt mã hoá thành 0, 1, 2, 3 ở cell 20. |
| 9–11 | Tạo `LABEL_MAP` dùng chung. Dòng 11 chuyển `unripe`, hai cách viết `half ripe/half_ripe`, `ripe` và `overripe` về tên thống nhất. |
| 13 | `green` vào Unripe. Ba cách viết `semi ripe`, `semi-ripe`, `semi_ripe` vào Half_Ripe. Nguồn nào có khoá `ripe` hay `overripe` cũng tra được nhờ dòng 11. |
| 15–16 | `class a/b/c/d` lần lượt vào bốn mức theo thứ tự dòng 6. Đây là ánh xạ xấp xỉ giữa các hệ nhãn, đặc biệt ở ranh giới mức chín liền kề. |
| 17 | Danh sách từ khoá nhận ra thư mục ảnh tăng cường, tổng hợp hoặc chỉnh sáng. Việc bỏ từ đầu hạn chế bản sao có biến đổi lọt vào nguồn dữ liệu gốc. |
| 19 | Tập hợp bảy đuôi JPG, JPEG, PNG, BMP, TIF, TIFF, WEBP cho phép lọc đường dẫn nhanh. Đuôi file mới là điều kiện ứng viên, ảnh còn phải giải mã được. |
| 22 | Regex bắt toàn bộ tên không đuôi từ `^` đến `$`. Nhóm 1 là giống gồm chữ Latin, nhóm 2 là nhãn có ít nhất một ký tự, bắt ngắn nhất để khớp phần sau. Một trong top/bottom/left/right xuất hiện nhưng không lưu vào nhóm bắt. Nhóm 3 là số ID. `IGNORECASE` chấp nhận hoa/thường. |
| 25–26 | Định nghĩa `read_rgb(path)`, trả mảng ảnh màu. Docstring cho biết cách đọc qua byte nhằm hỗ trợ đường dẫn có dấu. |
| 28 | `np.fromfile` đọc nội dung file thành dãy byte `uint8`. `imdecode(..., IMREAD_COLOR)` giải mã thành ảnh 3 kênh BGR, kể cả khi ảnh nguồn có biểu diễn màu khác. |
| 29–30 | Nếu bộ giải mã trả `None`, ném `ValueError` kèm đường dẫn. File bị thiếu có thể gây lỗi ngay khi đọc byte. |
| 31 | `cvtColor` đổi BGR sang RGB để các phép dùng tên RGB và phần vẽ hiểu đúng màu. |
| 34–35 | `read_mask(path)` đọc mask do chính pipeline lưu, trả mảng Boolean hai chiều. |
| 37 | Giải mã một kênh xám rồi so từng pixel với 127. Với PNG chứa 0 hoặc 255, kết quả là False ở nền và True ở vùng giữ. Hàm giả định mask đọc được. |

**Cell 7, dòng 1** nhắc ánh xạ là xấp xỉ. **Cell 8, dòng 2** biến từ điển thành `Series` tên “nhãn chung”, với khoá là tên thư mục và giá trị là nhãn đích. Jupyter hiển thị 13 khoá để rà soát. **Cell 9, dòng 1** mở bước thu thập.

### Cell 10 · Từ cây thư mục đến bảng ứng viên

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 2–3 | `collect_images(dataset_dirs)` nhận các tên nguồn và đường dẫn, trả bảng gồm `dataset, src_path, raw_label, label`. Ở bước này chưa đọc pixel. |
| 4 | Khởi tạo danh sách `rows` để tích luỹ một bản ghi cho mỗi đường dẫn đạt điều kiện. |
| 5–6 | Duyệt nguồn theo thứ tự trong từ điển rồi đổi chuỗi gốc thành `Path`. |
| 7–8 | Nếu gốc không phải thư mục đang có, dừng với `FileNotFoundError` kèm nguồn và đường dẫn. |
| 9 | `root.rglob("*")` duyệt mọi cấp con. `sorted` ổn định thứ tự trong từng nguồn, có ảnh hưởng khi cần giữ bản đầu trong số file trùng MD5. |
| 10–11 | Bỏ qua thư mục hoặc file có hậu tố viết thường ngoài danh sách cho phép. |
| 13 | Lấy đường dẫn của thư mục cha tương đối với gốc, chuyển thành chữ thường. Nhờ đó cả một nhánh nằm dưới thư mục tăng cường đều có thể bị nhận ra. |
| 14–15 | Nếu bất kỳ từ khoá loại trừ nào xuất hiện như chuỗi con trong đường dẫn thư mục, chuyển sang ứng viên kế tiếp. Tên file không tham gia điều kiện này. |
| 16 | Lấy tên thư mục cha trực tiếp làm `raw_label`, bỏ khoảng trắng hai đầu và chuyển chữ thường. Đây là phiên bản đã chuẩn hoá chữ của tên nguồn. |
| 17 | Chỉ chấp nhận nhãn tra được trong từ điển. Những thư mục phụ hoặc nhãn lạ không tạo hàng. |
| 18–19 | Thêm tên nguồn, đường dẫn gốc dạng chuỗi, tên lớp trước ánh xạ và tên lớp chung vào cùng một bản ghi. |
| 20–21 | Nếu cả ba nguồn gộp lại không đóng góp được ảnh nào, báo `RuntimeError`. Một nguồn riêng lẻ có 0 ảnh vẫn có thể qua nếu nguồn khác có ảnh. |
| 22 | Chuyển danh sách bản ghi sang DataFrame, giữ thứ tự hàng cho bước ghép vân tay. |

<a id="van-tay"></a>

## Cell 11–14 · Từ vân tay đến quyết định loại ảnh hoặc giữ cùng nhóm

**Cell 11, dòng 1, 3, 5 và 7** giới thiệu pHash. EDA của nhóm so aHash, dHash, pHash với hai độ dài 64 và 256 bit, dùng 400 ảnh × 7 biến đổi và 20.000 cặp đối chứng. Khi yêu cầu bắt 95% bản sao tổng hợp, pHash-256 cho FPR 0,240% trên cặp đối chứng, thấp nhất trong sáu lựa chọn. Ở **78 bit**, pHash-256 báo nhầm 48/20.000 lượt. pHash-64 báo nhầm 60 lượt ở ngưỡng so sánh riêng và có AUC cao hơn (0,9995 so với 0,9991). Nhóm ưu tiên FPR tại mục tiêu recall 95% vì báo nhầm có thể làm mất ảnh. [Đối chiếu sáu hash](01_eda.md#chon-hash) Nhóm chọn **10/24** cho hai quyết định thực tế và kiểm tra lại trên dữ liệu thật ở cell 30. Phép cắt viền có thể làm các hệ số DCT thay đổi lớn dù ảnh xuất phát từ cùng file. [EDA, mục 10, đặc biệt output cell 24](../../notebooks/eda.ipynb) · [Lý do nhóm chọn ngưỡng](../../notebooks/README.md)

### Cell 12 · Hai vân tay trên cùng một file

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 5–6 | `phash(gray, size=16)` nhận ảnh một kênh và quy định số hệ số trên mỗi chiều. Mặc định của **hàm nhóm viết** sinh `16²=256` giá trị Boolean. |
| 7 | Resize trực tiếp ảnh xám về `(4*size,4*size)`, tương ứng 64×64. `INTER_AREA` lấy mẫu theo diện tích khi thu nhỏ. Đổi sang `float32` làm đầu vào số thực cho DCT. Nhánh vân tay không pad vuông như ảnh đưa vào mô hình. |
| 9 | DCT hai chiều biểu diễn ảnh theo các thành phần cosin. Lát `[:size,:size]` lấy góc trên trái 16×16, gồm cả hệ số DC. Các hệ số tần số thấp phản ánh bố cục sáng tối tổng thể. |
| 11 | So từng hệ số với trung vị của cả khối. Hệ số bằng trung vị nhận False. `flatten()` xếp các hàng nối tiếp thành véc-tơ 256 phần tử. Ví dụ 8 vị trí khác nhau tương ứng khoảng cách 8 bit, hay 8/256 trong đơn vị của scikit-learn. |
| 14–15 | `fingerprint(path)` trả một tuple gồm MD5, pHash, chiều rộng, chiều cao, hoặc `None` ở nhánh lỗi giải mã được xử lý. |
| 16 | `read_bytes()` đọc một lần toàn bộ byte từ đĩa. MD5 dùng chính chuỗi byte này, nên đổi cách nén hoặc metadata có thể làm MD5 thay đổi dù hình vẽ giống nhau. |
| 17 | `np.frombuffer` xem buffer dưới dạng `uint8`, `imdecode` giải mã thành BGR để lấy kích thước và tính vân tay thị giác. |
| 18–19 | Gặp kết quả `None` thì trả dấu hiệu bỏ ảnh. Lỗi đọc file hoặc ngoại lệ do bộ giải mã ném ra có thể truyền ra ngoài vì không có `try/except`. |
| 20 | Đổi BGR sang ảnh xám. Tín hiệu dùng so gần trùng là sáng tối, nên hai ảnh có màu khác nhau vẫn có thể gần nhau. |
| 21 | Trả MD5 dạng chuỗi hex, pHash của ảnh xám, rồi `shape[1]` (rộng) và `shape[0]` (cao). Đây là kích thước ngay sau giải mã, trước khi pad và resize. |

**Cell 13, dòng 1** mở phần lọc trùng và gom nhóm. Một cụm dùng để **giữ một đại diện** ở bước lọc, còn nhóm tạo sau đó dùng để **giữ nguyên việc phân tập** của tất cả ảnh còn lại.

### Cell 14 · Đồ thị pHash và quy tắc làm sạch

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 8–9 | `near_pairs(H,max_bits)` nhận ma trận một hàng vân tay cho mỗi ảnh, trả hai mảng chỉ số song song. Cặp thứ k nằm ở vị trí `I[k], J[k]`. |
| 11 | Khoảng cách Hamming của thư viện là tỉ phần bit khác. Bán kính `max_bits/H.shape[1]+1e-9` đổi số bit sang tỉ phần, cộng dung sai rất nhỏ để giữ cặp đúng biên. Đồ thị thưa mặc định ghi quan hệ kề nên cả hai mã giống hệt nhau cũng tạo được cạnh. |
| 12–13 | Chỉ lấy tam giác trên với `k=1` và trích vị trí khác 0. Bỏ đường chéo tự nối và chiều lặp ngược lại, trả mỗi cặp đúng một lần. |
| 16–17 | `connected_groups(n,I,J)` coi mỗi ảnh là một đỉnh và mỗi cặp là một cạnh, trả một mã thành phần cho mỗi đỉnh. |
| 19 | Tạo ma trận COO thưa kích thước `n×n` với giá trị 1 tại các cạnh. Kích thước tường minh giữ cả ảnh đơn lẻ không có cạnh. |
| 20 | Tính thành phần liên thông như đồ thị vô hướng và chọn kết quả thứ hai, tức mảng mã nhóm. Nếu A gần B và B gần C thì A, C cùng thành phần, kể cả khi khoảng cách A–C vượt ngưỡng. |
| 23–24 | `drop_rows` nhận cùng lúc bảng thông tin, ma trận vân tay, mặt nạ Boolean đánh dấu bỏ, lý do và danh sách nhật ký. |
| 25 | Trích nguồn, đường dẫn và nhãn của các hàng bị đánh dấu. `assign(reason=reason)` thêm lý do rồi đưa bảng con vào nhật ký. |
| 26 | Dùng phủ định `~drop` lên cả bảng và ma trận để giữ đồng bộ. Đánh lại chỉ số bảng từ 0 giúp chỉ số hàng tiếp tục bằng vị trí ma trận. File nguồn vẫn ở trên đĩa. |
| 29–31 | `remove_duplicates` nhận hai cấu trúc đồng bộ cùng ngưỡng loại trùng, khởi tạo danh sách các bảng bị loại. Kết quả gồm bốn đối tượng ở dòng 58. |
| 34 | Nhóm theo MD5, đếm số **nhãn chung phân biệt** và phát số đó về mọi hàng trong nhóm bằng `transform`. Nhóm có hơn một nhãn tạo mặt nạ True cho toàn bộ bản sao trong nhóm. |
| 35 | Loại hết các hàng vừa đánh dấu với lý do “md5 trùng, khác nhãn”. Vì file y hệt đang được gán nhiều đáp án, chưa có căn cứ tự chọn đáp án đúng. |
| 38 | Sau khi loại mâu thuẫn, `duplicated("md5")` mặc định giữ lần xuất hiện đầu. Bỏ và ghi lý do cho mọi lần xuất hiện sau với MD5 đó. |
| 41–42 | Tìm cặp trong ngưỡng loại trùng trên dữ liệu vừa thu gọn. Lấy mảng nhãn cùng thứ tự với hàng của H. |
| 43–44 | So nhãn ở hai đầu cạnh. Chỉ đưa cạnh cùng nhãn vào đồ thị rồi tìm thành phần. Điều kiện giữ cùng nhãn đúng cho toàn bộ chuỗi cạnh của một cụm. |
| 45 | Tạo bảng mã cụm và diện tích gốc `w*h` cho từng hàng. Sắp giảm dần để ảnh có nhiều pixel nhất đứng trước trong cụm. |
| 46–47 | Giữ chỉ số của hàng xuất hiện đầu cho mỗi cụm rồi bỏ mọi dòng còn lại, ghi lý do “gần giống, cùng nhãn”. Code không có tiêu chí phụ về độ nét hay thứ tự nguồn khi hai diện tích bằng nhau. |
| 50–51 | Tính lại các cặp và mảng nhãn sau khi lọc vì chiều dài và vị trí hàng đã thay đổi. Cặp trong báo cáo chỉ gồm hai ảnh còn giữ. |
| 52–53 | Đánh dấu cạnh có nhãn hai đầu khác nhau rồi lọc cả hai mảng vị trí theo dấu này. |
| 54–57 | Tạo bảng `path_a,label_a,path_b,label_b`. Dòng 57 so bit theo từng cặp và cộng dọc chiều bit (`axis=1`) để ghi khoảng cách nguyên `hamming`. Cả hai ảnh vẫn đi tiếp để người dùng có thể rà nhãn tay. |
| 58 | Trả bảng và H sau lọc, ghép các lần loại thành một bảng đánh lại chỉ số, cùng bảng cặp còn nghi ngờ. |
| 61–62 | `fruit_id(dataset,src_path)` xây khoá theo quy tắc tên ảnh BananaID. Khoá gồm giống, nhãn trong tên và số thứ tự, vì một số đơn lẻ có thể xuất hiện ở nhiều giống hoặc lớp. |
| 63–64 | Với hai nguồn còn lại, trả `None` vì thiếu quy ước tên tương đương. |
| 65 | Lấy `Path(...).stem` để bỏ đuôi file. So với regex đã biên dịch ở cell 6. |
| 66 | Khi khớp, ghép tiền tố BananaID, giống và nhãn viết thường, ID đổi qua `int` để bỏ số 0 đầu. Ví dụ `Saba_Overripe_Bottom_0010.jpg` cho <code>BananaID&#124;saba&#124;overripe&#124;10</code>. Bốn góc có cùng khoá vì phần góc không xuất hiện trong kết quả. Sai kiểu tên trả `None`. |
| 69–71 | `make_groups` tìm cạnh pHash ở ngưỡng rộng 24 cho toàn bộ ảnh còn lại, bất kể nhãn và nguồn. |
| 74 | Nhóm theo `fruit_id`, lấy vị trí các hàng của mỗi quả. Mặc định pandas bỏ khoá thiếu, tránh gom tất cả ảnh nguồn khác vào một nhóm. |
| 75–76 | Với m ảnh của một quả, lặp vị trí ảnh thứ nhất m−1 lần trong I và thêm vị trí ảnh thứ 2 đến m vào J. Chỉ m−1 cạnh đã nối được tất cả góc. Quả còn một ảnh thêm 0 cạnh. |
| 77 | Lấy thành phần liên thông trên hợp hai loại cạnh. Một nhóm có thể chứa nhiều ID quả nếu một cạnh pHash nối chúng. |
| 80–85 | `threshold_sweep` nhận dữ liệu trước lọc và danh sách ngưỡng. Khác nhãn hoặc khác ID quả cung cấp tín hiệu để đánh giá khả năng gộp nhầm. Độ chính xác tuyệt đối cần đối chiếu thủ công các cặp chưa rõ. |
| 86–87 | Tìm tất cả cạnh một lần tại ngưỡng lớn nhất, rồi đếm số bit khác cho từng cạnh. Các ngưỡng nhỏ lấy tập con từ danh sách này. |
| 88–89 | Đưa MD5, nhãn, nguồn vào các mảng theo đúng hàng. Dựng lại mảng ID quả với `zip` nguồn–đường dẫn, dùng `dtype=object` để chứa cả chuỗi lẫn `None`. |
| 90–91 | Khởi tạo danh sách kết quả rồi duyệt từng ngưỡng theo thứ tự đã cho. |
| 92–93 | Mặt nạ k đòi khoảng cách ≤ ngưỡng và MD5 hai đầu khác nhau. Dùng k để lấy chỉ số cặp a,b. Các cặp y hệt byte sẽ được xử lý riêng ở bước MD5. |
| 94 | `both` ghi True khi **cả hai đầu** có ID quả. Tránh coi hai nguồn thiếu ID là “cùng quả” do cùng giá trị thiếu. |
| 95 | Thêm ngưỡng bit, phần trăm độ dài mã làm tròn một chữ số, số cặp thoả điều kiện. Một ảnh có thể góp mặt ở nhiều cặp. |
| 96 | Đếm cặp thuộc hai nguồn khác nhau. |
| 97 | Lấy trung bình Boolean “khác nhãn” trên tất cả cặp ở ngưỡng rồi nhân 100. Khi không có cặp nào, lưu 0,0 theo quy ước để tránh trung bình tập rỗng. |
| 98–99 | Trong phần có hai ID đã biết, đếm riêng ID trùng và ID khác. Hai cột dùng **số cặp**, còn dòng 97 dùng **phần trăm**. |
| 100 | Trả một hàng số liệu cho mỗi ngưỡng để cell 20 ghi CSV. |

<a id="chia-tap"></a>

## Cell 15–16 · Chia tập và kiểm tra rò rỉ

**Cell 15, dòng 1** mở bước chia tập. Đến đây mỗi hàng đã có nhãn chung, nguồn, mã nhóm và ID quả nếu biết. Hình dung một quả BananaID với bốn góc và một ảnh gần giống thuộc quả khác. Nếu năm ảnh nối thành một nhóm, bộ chia chỉ được chọn một tập cho cả năm. Chính ràng buộc này làm số ảnh mỗi tập có thể lệch mục tiêu.

### Cell 16 · Hai tầng chia dữ liệu

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 6 | `N_PARTS=20` là số phần tạm để ghép thành train/val/test. Một phần chiếm khoảng 5% dữ liệu đang xét. Đây là cách nhóm biểu diễn tỉ lệ theo bước 0,05. |
| 9–16 | `split_train_val_test(df,rows,ratio,seed)` chia riêng các vị trí trong `rows`. Hàm trả mảng dài bằng **toàn bộ** bảng. Các vị trí ngoài `rows` sẽ do bên gọi xử lý. Docstring giải thích việc ghép 3 phần test, 3 phần val, 14 phần train. |
| 18 | So tập hợp khoá với đúng ba tên `train,val,test`. Thiếu hoặc dư khoá đều gây `AssertionError`. |
| 19 | Sai số tuyệt đối của tổng các tỉ lệ so với 1 phải dưới `1e-9`, giúp chấp nhận sai số dấu phẩy động. |
| 20 | Nhân từng tỉ lệ với 20 để tính số phần tương ứng. |
| 21 | Mỗi kết quả phải cách số nguyên gần nhất dưới `1e-9`. Điều kiện này xác nhận bước 0,05. Hàm chưa kiểm tra riêng từng giá trị dương, nên ba điều kiện trên chưa bao quát mọi từ điển bất hợp lý. |
| 22 | Làm tròn số phần test và val thành số nguyên. Số phần dành cho train là số còn lại. |
| 24 | Ghép nhãn và nguồn thành một chuỗi cho từng ảnh. Với bốn nhãn và ba nguồn có thể có 12 tầng. Một tầng, chẳng hạn Ripe thuộc BananaID, sẽ được bộ chia cố gắng rải tương đối đồng đều. |
| 25 | Lấy mã nhóm của mỗi hàng theo thứ tự hiện tại. |
| 26 | Tạo `StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=seed)`. Giữ nguyên nhóm là ràng buộc. Phân bố các tầng chỉ xấp xỉ, nhất là khi nhóm lớn hoặc tầng hiếm. |
| 27 | Khởi tạo mảng chuỗi rỗng cho mọi hàng, `dtype=object` để tên tập dài ngắn khác nhau không bị cắt chữ. |
| 28 | `split(rows,strata[rows],groups[rows])` phát từng cặp chỉ số tương đối trong `rows`. `_` bỏ phần bổ sung, `part` giữ phần được xét lần này. `enumerate` đánh k từ 0 đến 19. |
| 30 | `rows[part]` đổi chỉ số cục bộ sang hàng toàn bảng. Với cấu hình hiện tại, k=0–2 nhận “test”, k=3–5 nhận “val”, k=6–19 nhận “train”. |
| 31 | Trả cách chia. Lần gọi external chỉ điền ba tập cho các nhóm ở miền trong. |
| 34–35 | `cv_folds(df,split,seed,n_folds=5)` tạo phép chia bên trong train phục vụ chọn siêu tham số. Năm fold này độc lập về mục đích với 20 phần tạm phía trên. |
| 36 | Điền toàn bộ mảng số nguyên bằng −1, quy ước hàng ngoài train. |
| 37 | `flatnonzero` lấy vị trí toàn bảng của các hàng mang tên “train”. |
| 38–39 | Tạo lại tầng nhãn × nguồn và lấy mã nhóm, lần này lọc cả hai theo chỉ số train. |
| 40 | Tạo bộ chia nhóm mới với năm fold, có xáo và seed như cách chia ngoài. Số 5 là mặc định của hàm nhóm viết, cũng trùng mặc định `n_splits` của API. `shuffle=True` là nhóm chủ động đặt. |
| 41–42 | Duyệt từng fold đánh giá nội bộ. Với fold thứ k, dùng `train[fold]` để tìm đúng vị trí toàn bảng rồi điền k. Ảnh cùng nhóm trong train nhận cùng mã fold. |
| 43 | Trả cột chứa 0–4 cho train và −1 cho phần còn lại. Các notebook mô hình có thể tái dùng cùng các fold. |
| 46–48 | `check_no_leakage` nhận một cách chia, ma trận vân tay, ngưỡng và tên để ghi báo cáo. Dựng bảng tạm chỉ gồm group, MD5, ID quả, tập. |
| 49–50 | Với mỗi khoá group, MD5 và fruit, đếm số tên tập phân biệt. Tất cả khoá có mặt phải xuất hiện trong đúng một tập. `groupby` bỏ ID quả bị thiếu, còn hai kiểm tra kia vẫn áp dụng cho những ảnh đó. Sai thì dừng với tên cách chia và khoá vi phạm. |
| 53 | Lập chỉ mục tìm lân cận theo Hamming trên vân tay **train**. Mỗi truy vấn chỉ lấy một láng giềng gần nhất. Đây là tra cứu vân tay phục vụ kiểm tra, chưa có mô hình dự đoán độ chín. |
| 54–56 | Khởi tạo các hàng báo cáo, lần lượt xét val, test, external. Chỉ truy vấn tập thực sự có ảnh, nên cách mixed bỏ qua external. |
| 57 | `kneighbors` trả khoảng cách và vị trí. Chọn phần khoảng cách `[0]`, lấy láng giềng đầu `[:,0]` cho mỗi ảnh rồi nhân 256 để đổi về bit. |
| 58 | Khoảng cách nhỏ nhất từ tập đang xét tới train phải **lớn hơn** ngưỡng 24. Chỉ một cặp cách 24 bit cũng làm điều kiện thất bại. |
| 59–60 | Ghi tên cách chia, tên tập, số ảnh truy vấn và khoảng cách nhỏ nhất về train. Số cuối là cực tiểu của cả tập. |
| 61 | Trả bảng để in. Kiểm tra nhóm ở dòng 50 bao phủ mọi cặp tập. Kiểm tra trực tiếp bằng láng giềng ở dòng 57–58 chỉ truy vấn các tập đối với train. |

Scikit-learn cung cấp phép phân tầng có ràng buộc nhóm. Việc chọn tầng kép nhãn × nguồn, chọn 20 phần, ghép thành 70/15/15, dùng cùng nhóm cho CV và giữ riêng BananaImageBD là thiết kế của dự án. Khi số nhóm hoặc số mẫu của tầng quá nhỏ, hàm của thư viện có thể cảnh báo hoặc không tạo được số phần yêu cầu. [Tài liệu StratifiedGroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedGroupKFold.html)

<a id="tao-mask"></a>

## Cell 17–18 · Tạo ảnh vuông và mặt nạ phân đoạn

**Cell 17, dòng 1 và 3** giới thiệu ảnh và mask 224×224, giả thuyết chọn kênh S và giới hạn của tiêu chí diện tích. Ảnh PNG được lưu với đầy đủ nền. Mask đi kèm cho phép các notebook mô hình quyết định cách dùng nền trên đúng ảnh đó.

### Cell 18 · Từng phép xử lý trên pixel

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 6–7 | `pad_square(rgb)` nhận ảnh màu và bổ sung đường biên đến khi khung trở thành hình vuông. |
| 8–9 | Lấy cao h, rộng w từ hai chiều đầu của mảng. Cạnh vuông s bằng kích thước lớn hơn. |
| 10 | Lấy phần nguyên của một nửa số pixel cần thêm cho phía trên và trái. |
| 11 | Phần còn lại đưa xuống dưới và bên phải, nhận cả pixel dư nếu chênh lệch lẻ. `BORDER_REPLICATE` kéo dài giá trị của pixel biên. Ví dụ ảnh 301×200 cần thêm 50 pixel trái và 51 phải. Nếu quả chạm khung, màu quả ở biên cũng có thể bị kéo dài. |
| 14–20 | `otsu_mask(rgb,min_area=0.02,max_area=0.95)` trả mask một kênh 0/255 và cờ thất bại. Khoảng 2–95% là điều kiện chấp nhận do nhóm đặt trên ảnh đã pad và resize. |
| 22 | Đổi RGB sang HSV, lấy kênh thứ 1 theo chỉ số bắt đầu từ 0, tức Saturation. Nền trắng/xám thường có S thấp, vỏ có màu thường có S cao. Làm mờ Gaussian 5×5 giảm nhiễu pixel. Sigma truyền bằng 0 để OpenCV xác định từ kích thước nhân. |
| 24 | Otsu chọn ngưỡng trên histogram S đã làm mờ của **từng ảnh**. Về toán, ngưỡng t tối đa hoá `w₀(t)w₁(t)[μ₀(t)−μ₁(t)]²`, với w là tỉ phần pixel và μ là S trung bình ở mỗi phía. `THRESH_BINARY` gán 255 khi vượt ngưỡng, còn lại là 0. Đối số 0 giữ chỗ cho ngưỡng tự tính. Dấu `_` bỏ giá trị ngưỡng được trả về và giữ ảnh nhị phân m. |
| 25 | Tạo phần tử cấu trúc elip 5×5 dùng kiểm tra lân cận trong hai phép hình thái. Giá trị 5 là kích thước nhóm đặt cho ảnh 224×224. |
| 27 | Phép mở (co vùng trắng rồi giãn) làm mất các đốm trắng nhỏ hoặc nhánh mỏng. Đặc điểm thật có kích thước nhỏ cũng có thể mất. |
| 28 | Phép đóng (giãn rồi co) khép khe nhỏ và nối khoảng đứt trên vùng vỏ. Vật thể ở quá gần nhau cũng có thể dính lại. |
| 31 | Gán nhãn vùng liên thông, cho phép 8 hướng kể cả đường chéo. `n` kể cả nền 0, `labels` ghi mã từng pixel, `stats` cho diện tích từng vùng, `_` bỏ tâm vùng. |
| 32–33 | Khi n > 1 thì có ít nhất một vùng trắng. Lấy cột diện tích pixel của các vùng 1 đến n−1. Loại hàng thống kê nền để nền lớn không chi phối. |
| 34 | Lấy vị trí vùng có diện tích ≥10% vùng lớn nhất rồi cộng 1 để khớp lại mã vùng của OpenCV. Đây là tỉ lệ **so với vùng lớn nhất**, không phải so với toàn ảnh. |
| 35 | `np.isin(labels,big)` cho mask Boolean gồm tất cả vùng đủ lớn. Cách này có thể giữ nhiều quả trong một hình. Nếu n=1, bỏ nhánh lọc và mask gốc đang rỗng đi tiếp. |
| 37 | Đổi về nhị phân bằng `m>0`, lấp những lỗ nền bị vùng trắng bao kín, đổi sang `uint8` rồi nhân 255. Ví dụ một vết thâm lọt giữa vỏ có thể trở lại vùng quả. |
| 40 | Tính tỉ phần pixel trắng. Cả hai đầu 0,02 và 0,95 đều được chấp nhận. Nhỏ hơn hoặc lớn hơn sẽ bật `failed`. |
| 41 | Nếu lỗi, tạo mảng cùng kích thước toàn 255 để các bước sau vẫn có ảnh hợp lệ, đồng thời giữ cờ True. Vì thế `mask_area` sau thay thế là 1,0 cho ảnh lỗi. |
| 44–46 | `mean_hue` tính một đặc trưng chẩn đoán màu. Hàm đổi ảnh RGB sang HSV 8 bit theo quy ước OpenCV thông thường. Kênh H biểu diễn góc theo đơn vị 2 độ. |
| 47 | Chỉ giữ pixel đồng thời có S>60, V>50 và thuộc mask Boolean. Ngưỡng S bỏ vùng xám gần như không có sắc độ, V tránh pixel tối có màu khó tin cậy. Các số cắt là lựa chọn trong mã. |
| 48 | Nếu có ít nhất 8 pixel đạt, lấy trung bình số học H rồi nhân 2 ra độ. Ít hơn 8 thì trả NaN. Đây là trung bình tuyến tính nên sắc độ nằm hai phía biên 0°/360° có thể cho trung bình sai trực giác. |
| 51–52 | `save_image_and_mask` nhận đường dẫn gốc, hai đường dẫn đích và cạnh ảnh. Hàm vừa ghi đĩa vừa trả ba số liệu để nối vào manifest. |
| 53–54 | Đọc ảnh RGB, pad vuông trước rồi mới thu/phóng đồng dạng đến `(size,size)` bằng `INTER_AREA`. Cách này giữ tỉ lệ quả và đồng bộ kích thước cho các mô hình. |
| 55 | Phân đoạn trên chính ảnh sau resize. Vì vậy mỗi pixel mask tương ứng một pixel trên PNG đích. |
| 56–57 | Tạo cây thư mục cha của ảnh và mask kể cả các cấp trung gian. `exist_ok=True` cho phép nhiều ảnh cùng ghi vào một thư mục đã có. |
| 58 | Đổi RGB về BGR theo API ghi màu của OpenCV. Đuôi `.png` chọn bộ mã hoá PNG. |
| 59 | Ghi mask 0/255 một kênh, nền 0 và vùng giữ 255. Hai lời gọi `imwrite` không kiểm tra cờ thành công được trả về. |
| 60 | Trả diện tích tương đối của mask cuối cùng, cờ lỗi và hue tính trên ảnh/miền giữ. Khi fallback dùng cả ảnh, các pixel nền có đủ S và V cũng có thể tham gia vào hue. |

Nguồn gốc của **tiêu chuẩn chọn ngưỡng** là Otsu (1979). OpenCV hiện thực phép ngưỡng. Việc áp vào kênh S của ảnh chuối, ghép Gauss → mở/đóng → giữ vùng ≥10% → lấp lỗ → kiểm diện tích là cách nhóm chọn và kết hợp các kỹ thuật. README ghi lý do giảm nhiễu, giữ nhiều quả và loại mảnh vụn. Notebook không cung cấp thí nghiệm quét để chứng minh 5×5, 10%, 2–95% hoặc các ngưỡng màu là tối ưu. Nền nhiều màu có thể qua điều kiện diện tích dù mask sai, nên cell 42 còn kiểm tra bằng mắt. [Otsu, 1979](https://doi.org/10.1109/TSMC.1979.4310076) · [OpenCV về threshold và Otsu](https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html) · [Hình thái nhị phân trong SciPy](https://docs.scipy.org/doc/scipy/tutorial/ndimage.html) · [Giải thích và tài liệu nhóm trích, mục 3.2](../../notebooks/README.md)

## Cell 19–22 · Chạy sáu bước, tạo manifest và đọc lại dữ liệu

**Cell 19, dòng 1** giới thiệu hàm điều phối và hai hàm dùng sau khi ghi dữ liệu. Các cell ở phía trên đã định nghĩa hàm. Cell 20 tiếp tục định nghĩa và cell 22 mới gọi cả quy trình.

### Cell 20 · Thứ tự chạy của `preprocess`

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 4–7 | Hai đối số bắt buộc là các thư mục đầu vào và thư mục đích. Dòng 4 đặt kích thước và ngưỡng xoá mặc định, dòng 5 đặt ngưỡng nhóm và tên nguồn ngoài, dòng 6 đặt tỉ lệ và seed. Dòng 7 đặt `n_jobs=-1` và các điểm quét dự phòng. Cell 22 truyền cấu hình đầu notebook cho mọi tham số này trừ `n_jobs`. |
| 8–18 | Docstring liệt kê kết quả trên đĩa. Một dòng manifest liên kết với một PNG màu và một PNG mask trong các thư mục theo nguồn/lớp. Ba CSV phụ lưu ảnh bị lọc trùng, cặp trái nhãn và khảo sát ngưỡng. |
| 19–20 | Tạo đối tượng đường dẫn ra và thư mục kể cả các cấp cha, chấp nhận thư mục đã tồn tại. Các CSV cùng tên ở lần chạy sau sẽ được ghi lại. |
| 21 | Tạo bộ chạy song song của joblib. `n_jobs=-1` yêu cầu dùng các CPU khả dụng, `batch_size=32` gom 32 công việc mỗi lô để giảm chi phí điều phối. Số 32 này liên quan xử lý file, không liên quan batch học. |
| 24–25 | Thu đường dẫn, in số hàng ban đầu và số ảnh từng nguồn bằng `value_counts().to_dict()`. Đây là số sau lọc thư mục/nhãn và trước kiểm giải mã. |
| 28 | Tạo một việc `fingerprint(p)` cho từng `src_path`. Joblib trả danh sách kết quả theo thứ tự đầu vào để có thể ghép đúng hàng. |
| 29 | Mảng `readable` đánh dấu các kết quả khác `None`. |
| 30–31 | Cùng loại vị trí lỗi khỏi bảng và danh sách tuple. Đặt lại chỉ số bảng để đồng bộ với ma trận sắp dựng. Các lỗi giải mã bỏ ở đây không có trong `removed.csv`. |
| 32–34 | Cột `md5` lấy phần tử 0, `w` lấy phần tử 2, `h` lấy phần tử 3 của từng tuple. Thứ tự này khớp cell 12 dòng 21. |
| 35 | `np.stack` xếp các véc-tơ tại phần tử 1 thành ma trận `H` cỡ n×256. Nếu mọi ảnh đều bị bỏ thì mảng rỗng không thể stack. |
| 36 | In n sau lọc và số phần tử False trong `readable` bằng cách đếm phủ định của mảng Boolean. |
| 37–38 | Quét ngưỡng trước khi xoá bản sao. Ghi `threshold_sweep.csv`, bỏ cột chỉ số pandas vì một hàng đã được định danh bằng giá trị ngưỡng. |
| 39–40 | In hai ngưỡng được chọn, sau đó in toàn bảng khảo sát. Code không tự tìm một hàng tốt nhất rồi đổi ngưỡng vận hành. |
| 43 | Chạy quy tắc a–d của cell 14 và thay thế đồng thời `df,H` bằng tập sau lọc. Nhận cả nhật ký loại và bảng nghi vấn. |
| 44–45 | Ghi `removed.csv` (một hàng mỗi ảnh bị loại ở bước này) và `cross_label_pairs.csv` (một hàng mỗi cặp còn lại khác nhãn, cách nhau ≤10 bit). |
| 46 | In ba đại lượng theo đúng đơn vị gồm số ảnh bỏ, số ảnh giữ và số cặp nghi vấn. |
| 49–50 | Dựng ID quả cho từng hàng còn lại. Kết hợp cạnh cùng ID quả và cạnh pHash ≤24 để lập cột `group` cuối cùng trước khi chia. |
| 51 | Đếm số ảnh còn lại của BananaID và số ID quả khác rỗng trên bảng. Hai số so sánh được vì hàm chỉ cấp ID cho BananaID. |
| 52–53 | In số nhóm phân biệt, số ảnh của nhóm đông nhất, số ID quả phân biệt và số ảnh BananaID có ID. `nunique()` bỏ giá trị thiếu. |
| 54–55 | Nếu một số ảnh BananaID thiếu ID, in cảnh báo số lượng. Các ảnh ấy vẫn có thể được nối nhóm bằng pHash. |
| 58–59 | Lấy vị trí 0 đến n−1 của mọi hàng và tạo `mixed` bằng cách chia toàn bộ. |
| 62 | Tìm các mã nhóm có ít nhất một ảnh mang nhãn nguồn `external_dataset`. Đánh dấu **mọi hàng có một trong các mã này**. Nếu có nhóm xuyên nguồn thì các ảnh nguồn khác cùng nhóm cũng được giữ ngoài train. |
| 63–64 | Chỉ chia train/val/test cho chỉ số không được đánh dấu rồi điền chuỗi “external” cho tất cả vị trí đã đánh dấu. |
| 65–67 | Với mỗi cặp tên–mảng chia, ghi cột `split_mixed` hoặc `split_external` và tính fold CV tương ứng. Cùng ảnh có thể mang vai trò khác nhau giữa hai thiết kế thí nghiệm. |
| 68 | Chạy tất cả kiểm tra của cell 16 rồi in bảng khoảng cách. Khi một `assert` thất bại, việc thực thi thông thường dừng trước bước xuất bộ ảnh hoàn chỉnh. |
| 70–71 | Bỏ các hàng có chuỗi “external” khỏi mẫu số. Lấy tần suất tương đối, nhân 100, làm tròn một chữ số và in theo thứ tự train, val, test. |
| 72 | In thông báo hoàn thành kiểm tra sau khi cả hai vòng đều qua. Phạm vi kết luận là các khoá nhóm, MD5, ID quả đã biết và độ gần pHash do code kiểm tra. |
| 75 | Mã hoá nhãn qua vị trí trong `CLASS_NAMES`. `Half_Ripe` chẳng hạn nhận 1 ở mọi nguồn. |
| 76 | Dựng tên `image_id` từ nguồn, dấu gạch dưới và 12 ký tự đầu MD5. Pipeline dùng tên này làm định danh. Code không kiểm tra riêng va chạm giữa hai tiền tố 12 ký tự. |
| 77–78 | Tạo hai đường dẫn **tương đối** theo cây `images/<dataset>/<label>/<image_id>.png` và cây `masks/...` tương ứng. |
| 79–80 | `zip` ghép đúng đường dẫn gốc, đường dẫn ảnh ra và đường dẫn mask ra theo hàng. Nối với thư mục đích rồi chạy `save_image_and_mask` song song cho mỗi ảnh. |
| 81 | `zip(*info)` chuyển danh sách các bộ ba theo ảnh thành ba cột theo đại lượng. Mỗi hàng nhận đúng diện tích mask, cờ lỗi và hue của ảnh đó. |
| 82 | In số ảnh và tỉ lệ `mask_failed` trung bình, định dạng phần trăm có **một chữ số sau dấu thập phân**. |
| 84–86 | Liệt kê 20 cột theo thứ tự cố định. Dòng 84 chứa định danh, nguồn, nhãn, đường dẫn và khoá nhóm/quả. Dòng 85 chứa tập và fold cho hai thiết kế. Dòng 86 chứa thống kê mask, vân tay byte, kích thước gốc và đường dẫn nguồn. |
| 87–89 | Chỉ lấy các cột đó, ghi `manifest.csv` không kèm chỉ số, rồi trả DataFrame cùng nội dung để các cell sau thống kê. Véc-tơ pHash không được xuất vào manifest. |

### Cell 20 · Đọc manifest và xem đường viền

| Dòng | Lệnh và ý nghĩa |
|---|---|
| 92–94 | `load_manifest(data_dir)` mở `manifest.csv` dưới gốc kho dữ liệu đang gắn. |
| 95–97 | Ghép `data_dir` vào từng đường dẫn ảnh và mask rồi trả bảng mới đọc. Khi gốc là tuyệt đối, hai cột này trở thành đường dẫn tuyệt đối, dùng được dù dataset đã di chuyển. `src_path` vẫn tham chiếu chỗ đặt ảnh thô ở lần chạy gốc. |
| 100–102 | `show_masks` nhận manifest có đường dẫn sử dụng được. Mặc định lấy ba ảnh mỗi tổ hợp nguồn–lớp, seed lấy mẫu là 42. |
| 104 | Lấy ngẫu nhiên đúng `n_per_class` ảnh **có hoàn lại** cho mỗi tổ hợp hiện diện. Nhờ vậy một tổ chỉ có một ảnh vẫn vẽ được ba ô, nhưng một ảnh cũng có thể xuất hiện lặp. |
| 105–106 | Sắp tên nguồn để cố định thứ tự hàng. Số cột bằng bốn lớp nhân ba mẫu, tức 12 theo mặc định. |
| 107 | Tạo khung có ba hàng khi đủ ba nguồn. Chiều rộng là 1,6 inch mỗi cột và cao 1,9 inch mỗi hàng. `squeeze=False` duy trì ma trận trục hai chiều ngay cả trường hợp chỉ có một hàng. |
| 108–109 | Duyệt các trục qua `ravel()` rồi ẩn trục toạ độ để nhìn rõ ảnh và đường viền. |
| 110–112 | Duyệt nguồn theo hàng r, nhãn theo cụm cột c và lọc mẫu đúng hai điều kiện. Nếu thiếu hẳn tổ hợp này thì các ô của nó để trống. |
| 113–114 | Duyệt các bản ghi mẫu, đánh số k trong nhóm ba ảnh và đọc đúng PNG màu từ đường dẫn. |
| 116–117 | Đọc mask Boolean, đổi sang 8 bit rồi tìm đường bao ngoài bằng `RETR_EXTERNAL`. `CHAIN_APPROX_SIMPLE` rút gọn các đoạn thẳng. Bỏ thông tin phân cấp đường bao vì chỉ cần vẽ viền ngoài. |
| 118–119 | Chọn ô `[r,c*n_per_class+k]`. Vẽ toàn bộ đường bao (`-1`) dày 2 pixel, màu `(255,0,0)` trên **bản sao mảng RGB** rồi đưa vào `imshow`, nên viền có màu đỏ. |
| 120 | Tiêu đề dùng 10 ký tự đầu của tên nguồn, nhãn và chữ “LỖI” khi cờ fallback bật, cỡ chữ 6. |
| 121–122 | Căn khoảng cách giữa các ô và trả figure để Jupyter hiển thị. |

**Cell 21, dòng 1** đánh dấu điểm chạy. **Cell 22, dòng 2–4** gọi `preprocess` bằng cấu hình cell 3. Dòng 2 truyền hai thư mục, kích thước và ngưỡng lọc, dòng 3 truyền ngưỡng nhóm, lưới khảo sát và nguồn ngoài, dòng 4 truyền tỉ lệ cùng seed. Biến `manifest` nhận bảng với đường dẫn tương đối. Nhật ký cho biết 1.960 ảnh BananaID, 820 BananaImageBD và 3.494 BananaRipeness_GitHub đều đọc được. Sau lọc, lần chạy lưu 6.082 cặp ảnh–mask. EDA có output khảo sát 6.275 ảnh ở cell 25 của notebook riêng. Khi báo cáo tiền xử lý dùng **6.274** từ chính lần chạy này. [Output cell 22](../../notebooks/preprocessing.ipynb) · [EDA](../../notebooks/eda.ipynb)

<a id="manifest"></a>

### Đọc một hàng trong manifest

| Cột | Dùng thế nào ở bước sau |
|---|---|
| `image_id`, `dataset` | Liên kết dự đoán với ảnh đã xử lý và xác định nguồn để so sánh theo miền. |
| `label`, `label_idx`, `raw_label` | Nhãn chung dạng chữ, nhãn số 0–3 mà mô hình học, và tên lớp lấy từ nguồn sau khi bỏ khoảng trắng/đổi chữ thường. Cho phép truy lại ảnh Class B được xếp vào Half_Ripe. |
| `image_path`, `mask_path` | Tìm PNG ảnh và mask theo cùng gốc dữ liệu, kể cả khi Kaggle gắn dataset dưới một thư mục mới. |
| `group`, `fruit_id` | `group` có cho mọi ảnh, biểu diễn liên thông theo vân tay/ID. `fruit_id` có khi quy tắc BananaID khớp và theo dõi các góc chụp của một quả. Giá trị nhóm là mã định danh cục bộ của lần chạy. |
| `split_mixed`, `cv_fold_mixed` | Xác định train/val/test khi trộn ba nguồn. Fold chỉ có ý nghĩa cho các hàng train trong chính cách chia này. |
| `split_external`, `cv_fold_external` | Xác định train/val/test miền trong hoặc external. Mẫu external, val và test có fold −1. |
| `mask_area`, `mask_failed`, `hue` | Tỉ phần mask sau fallback, cờ đã thay mask bằng toàn ảnh, hue trung bình theo độ có thể thiếu. Dùng để kiểm tra tiền xử lý và diễn giải ảnh bất thường. |
| `md5`, `w`, `h`, `src_path` | Truy ngược nội dung file gốc, kích thước gốc sau giải mã và vị trí gốc. Kích thước của PNG đầu ra là 224×224 bất kể `w,h`. |

<a id="kiem-ke"></a>

## Cell 23–30 · Đọc kết quả làm sạch

**Cell 23, dòng 1, 3** giới thiệu kiểm kê ảnh còn giữ theo nguồn và nhãn. **Cell 24, dòng 2** dùng `pd.crosstab` để đếm hàng, rồi `[CLASS_NAMES]` sắp cột theo tiến trình chín. Cộng từng hàng có thể kiểm tra chéo với log ban đầu và bảng loại ở cell 26.

| Nguồn | Unripe | Half_Ripe | Ripe | Overripe | Còn lại | Đầu vào |
|---|---:|---:|---:|---:|---:|---:|
| BananaID | 408 | 487 | 616 | 448 | 1.959 | 1.960 |
| BananaImageBD | 210 | 203 | 198 | 202 | 813 | 820 |
| BananaRipeness_GitHub | 1.421 | 758 | 495 | 636 | 3.310 | 3.494 |
| Tổng | 2.039 | 1.448 | 1.309 | 1.286 | **6.082** | **6.274** |

**Cell 25, dòng 1** đặt câu hỏi ảnh nào đã bị bỏ. **Cell 26, dòng 2** đọc lại `removed.csv`. **Dòng 3** nhóm theo cặp (nguồn, lý do) và dùng `.size()` đếm hàng bị bỏ. Các tổ hợp không thấy trong output có số lượng bằng 0 ở lần chạy này.

| Nguồn | MD5 trùng, khác nhãn | MD5 trùng, cùng nhãn | pHash gần, cùng nhãn | Tổng bỏ |
|---|---:|---:|---:|---:|
| BananaID | 0 | 0 | 1 | 1 |
| BananaImageBD | 2 | 0 | 5 | 7 |
| BananaRipeness_GitHub | 2 | 11 | 171 | 184 |
| Tổng số **ảnh** | 4 | 11 | 177 | **192** |

**Cell 27, dòng 1** giới thiệu những cặp cần xem bằng mắt. **Cell 28, dòng 2** đọc lại `cross_label_pairs.csv`, **dòng 3** in tổng số 17 cặp và **dòng 4** chỉ hiển thị 10 cặp đầu. Trong phần thấy được có cặp Half_Ripe/Ripe cách 2 bit và cặp Overripe/Half_Ripe cách 10 bit. Điểm gần đánh dấu nghi vấn, còn quyết định đổi nhãn cần xem ảnh và tiêu chí gán nhãn. Không có lệnh đổi nhãn ở cell này. Cặp khác nhãn gần đến mức này sẽ có cạnh khi tạo nhóm ở ngưỡng 24, nên hai ảnh được chia cùng tập.

**Cell 29, dòng 1, 3 và 5–7** giải thích cách đọc kiểm tra ngưỡng trước khi xoá. Khác ID quả là bằng chứng trực tiếp trong phạm vi các tên BananaID hợp lệ. Khác nhãn có thể phản ánh hai quả khác nhau hoặc một nội dung bị gán hai nhãn. **Cell 30, dòng 2** đọc lại toàn bộ `threshold_sweep.csv` do cell 20 lưu. Dưới đây là đủ 11 điểm. Cột “khác nguồn” bằng 0 tại mọi điểm.

| Ngưỡng bit | % của 256 bit | Cặp khác MD5 trong bán kính | Khác nhãn (%) | Cùng quả BananaID | Khác quả BananaID |
|---:|---:|---:|---:|---:|---:|
| 4 | 1,6 | 79 | 10,1 | 1 | 0 |
| 6 | 2,3 | 134 | 7,5 | 1 | 0 |
| 8 | 3,1 | 168 | 8,3 | 1 | 0 |
| **10** | **3,9** | **198** | **8,6** | **1** | **0** |
| 12 | 4,7 | 207 | 9,7 | 1 | 0 |
| 16 | 6,2 | 225 | 9,8 | 1 | 0 |
| 20 | 7,8 | 245 | 9,0 | 1 | 4 |
| **24** | **9,4** | **265** | **9,1** | **1** | **7** |
| 28 | 10,9 | 311 | 9,6 | 1 | 11 |
| 32 | 12,5 | 349 | 9,7 | 5 | 19 |
| 40 | 15,6 | 455 | 13,4 | 7 | 56 |

Ở 10 bit, chưa thấy cặp khác ID **trong phần có ID để kiểm tra**, nhưng vẫn có cặp khác nhãn. Vì vậy, thao tác xoá yêu cầu cùng nhãn và chỉ giữ đại diện của từng thành phần. Ở 24 bit đã có 7 cặp xác nhận khác quả. Nhóm chấp nhận mức gộp này vì cả hai ảnh vẫn được giữ để học hoặc đánh giá trong cùng một tập. Đến 40 bit, số cặp khác quả lên 56, cho thấy nâng ngưỡng tiếp có thể nối nhiều quả khác nhau. Việc dùng ID độc lập với pHash cũng quan trọng vì 24 bit chỉ phát hiện được **một cặp** cùng ID trong phần khác MD5, trong khi có 490 quả được chụp ở nhiều góc.

## Cell 31–36 · Đối chiếu hai cách chia

**Cell 31, dòng 1** xác định tập test của `mixed` lấy từ các nguồn đã có mặt trong train. **Cell 32, dòng 2** đếm hàng theo `split_mixed × label` rồi sắp bốn cột bằng `CLASS_NAMES`. Tỉ lệ in trong cell 22 lấy theo tổng số ảnh nên có thể khác tỉ lệ số nhóm.

| Mixed | Unripe | Half_Ripe | Ripe | Overripe | Tổng | % của 6.082 ảnh |
|---|---:|---:|---:|---:|---:|---:|
| Train | 1.430 | 1.037 | 922 | 910 | 4.299 | 70,7 |
| Val | 300 | 210 | 192 | 192 | 894 | 14,7 |
| Test | 309 | 201 | 195 | 184 | 889 | 14,6 |

**Cell 33, dòng 1** diễn giải tập `external`. **Cell 34, dòng 2** đếm theo `split_external × dataset` để đọc trực tiếp nguồn đi vào từng tập. Toàn bộ 813 ảnh BananaImageBD cùng ở external. Ba tập miền trong có 5.269 ảnh, chia theo tỉ lệ thực 70,8% / 14,8% / 14,3% sau làm tròn.

| Cách chia external | BananaID | BananaImageBD | BananaRipeness_GitHub | Tổng |
|---|---:|---:|---:|---:|
| Train | 1.435 | 0 | 2.297 | 3.732 |
| Val | 276 | 0 | 506 | 782 |
| Test | 248 | 0 | 507 | 755 |
| External | 0 | 813 | 0 | 813 |

**Cell 35, dòng 1** nêu mục đích kiểm tra theo quả. **Cell 36, dòng 2** lọc đúng các hàng BananaID. **Dòng 3** in số ID khác nhau, số hàng có ID, tổng số hàng. Có 490 quả và 1.959/1.959 ảnh có ID sau lọc. **Dòng 4** nhóm từng quả, đếm số tập phân biệt ở mỗi cột chia rồi lấy cực đại qua mọi quả. Cả `split_mixed` và `split_external` đều cho 1. Ban đầu có 490×4=1.960 ảnh, một ảnh bị lọc trùng nên số góc còn lại của từng quả có thể ít hơn bốn.

| Cách chia | So với train | Ảnh được truy vấn | Số bit nhỏ nhất đến một ảnh train, từ cell 22 |
|---|---|---:|---:|
| Mixed | Val | 894 | 26 |
| Mixed | Test | 889 | 26 |
| External | Val miền trong | 782 | 26 |
| External | Test miền trong | 755 | 26 |
| External | BananaImageBD | 813 | 48 |

Cả năm khoảng cách đều vượt 24. Kết hợp với kiểm tra ID và group, đây là bằng chứng các quan hệ **đã định nghĩa trong pipeline** không vượt biên tập. Hai ảnh của cùng quả chụp ở góc khác hẳn, thuộc nguồn thiếu ID và có pHash xa nhau vẫn có thể rơi vào hai tập. Toàn bộ việc dò trùng và xây nhóm dùng được cả ba nguồn trước bước huấn luyện để ngăn ảnh liên quan xuất hiện hai phía. Khi diễn giải “kiểm định ngoài”, cần nêu rõ BananaImageBD đã tham gia khâu rà dữ liệu và mask chẩn đoán dù chưa dùng để học trọng số trong cách chia external.

## Cell 37–42 · Dùng màu và đường viền để đánh giá mask

**Cell 37, dòng 1–2** nêu kỳ vọng màu vỏ chuyển dần từ xanh sang vàng rồi nâu. **Cell 38, dòng 2** đưa nguồn xuống hàng, nhãn lên cột, lấy trung bình cột `hue` bằng `pivot_table`, sắp theo thứ tự chín rồi làm tròn một chữ số. Đây là trung bình **của các hue theo ảnh**. Mỗi ảnh có hue hợp lệ góp một giá trị, pixel của một ảnh lớn không được tăng trọng số, các giá trị NaN được bỏ qua.

| Hue trung bình (độ) | Unripe | Half_Ripe | Ripe | Overripe |
|---|---:|---:|---:|---:|
| BananaID | 65,8 | 56,2 | 46,0 | 39,3 |
| BananaImageBD | 77,2 | 52,6 | 44,1 | 42,3 |
| BananaRipeness_GitHub | 94,3 | 65,6 | 50,3 | 46,8 |

Cả ba hàng giảm theo kỳ vọng. Xu hướng gộp lớp hỗ trợ kiểm tra chiều của ánh xạ A–D và tính hợp lý của vùng lấy màu. Một vài ảnh gán nhầm nhãn hoặc mask sai vẫn có thể bị che lấp trong trung bình.

**Cell 39, dòng 1** giới thiệu cơ chế dùng toàn ảnh khi mask bất thường. **Cell 40, dòng 2** lấy trung bình cột Boolean `mask_failed` cho từng nguồn/lớp rồi làm tròn ba chữ số. Chỉ GitHub–Overripe có giá trị **0,002**. Tổ này có 636 ảnh và chỉ 1/636 ≈ 0,00157 làm tròn thành 0,002. Có một ca fallback trong 6.082 ảnh, xấp xỉ **0,0164%**, nên tổng ở cell 22 in **0,0%** sau làm tròn. `mask_failed=False` chỉ xác nhận diện tích nằm trong khoảng quy định.

**Cell 41, dòng 1** yêu cầu đối chiếu bằng mắt. **Cell 42, dòng 2** đọc manifest để có đường dẫn sử dụng được rồi gọi `show_masks`. Dấu chấm phẩy cuối câu lệnh ẩn biểu diễn văn bản của giá trị trả về trong IPython, figure vẫn xuất hiện. Output đã lưu có **36 ô**, ba nguồn × bốn lớp × ba mẫu. Ngay trên hình, các ảnh BananaID hàng đầu có đường đỏ bám quanh quả. Ở một số quả BananaImageBD–Overripe rất tối, đường đỏ chỉ bao quanh một phần vỏ. Hàng GitHub có mẫu đường đỏ chạy theo mép nền, chẳng hạn ảnh Unripe thứ ba và ảnh Overripe thứ hai. Đây là lý do cần xem hình ngay cả khi tỉ lệ fallback thấp. Notebook không có mask chuẩn để tính độ chồng lấp IoU hay Dice. [Hình đầu ra tại cell 42](../../notebooks/preprocessing.ipynb)

## Trả lời khi bảo vệ đồ án

- **Vì sao phân biệt MD5, pHash và ID quả?** MD5 kiểm tra nội dung file ở mức byte. pHash cho phép tìm ứng viên sau đổi nén hoặc kích thước. ID quả nối các góc chụp khác rất xa về bố cục. Lần chạy này có 490 quả BananaID, còn ở ngưỡng 24 bit chỉ một cặp khác MD5 được pHash tìm thấy là cùng quả.
- **Vì sao dùng hai ngưỡng?** Xoá một ảnh làm mất dữ liệu nên dùng 10 bit và yêu cầu cùng nhãn. Gom hai ảnh chỉ ràng buộc việc chia tập, nên dùng 24 bit để phòng bản sao bỏ sót. Ngưỡng được nhóm chọn dựa trên EDA và kiểm tra trên dữ liệu thật. Công trình về hash cảm nhận cung cấp cơ sở dùng dấu vân tay thị giác và khoảng cách, còn các số vận hành thuộc thí nghiệm của nhóm. [Khảo sát hash cảm nhận của Zauner, 2010](https://www.phash.org/docs/pubs/thesis_zauner.pdf) · [Đối chứng của nhóm](../../notebooks/eda.ipynb)
- **Ảnh ở test có liên quan đến train không?** Theo khoá nhóm, MD5 và ID quả đã biết, mỗi khoá nằm trong đúng một tập. Khoảng cách pHash nhỏ nhất tới train là 26 bit ở hai tập test và 48 bit ở external, đều vượt 24. Với nguồn thiếu ID, kết quả chỉ loại trừ được quan hệ mà vân tay và ngưỡng phát hiện.
- **Vì sao phải ghi manifest thay vì mỗi mô hình chia ảnh lại?** File này giữ cả cách chia, fold và ID nhóm ứng với từng PNG. Nhờ đó hai mô hình đánh giá trên cùng danh sách ảnh trong một thí nghiệm và có thể truy ngược một dự đoán sai về nguồn, nhãn, mask ban đầu.
- **Tỉ lệ lỗi mask thấp cho biết điều gì?** Một ảnh kích hoạt fallback diện tích. Để đánh giá đường bao có bám đúng quả, cần xét trực tiếp các ảnh có viền đỏ. Ở nền phức tạp hoặc quả tối, hình cell 42 cho thấy các sai khác mà kiểm tra diện tích bỏ qua.

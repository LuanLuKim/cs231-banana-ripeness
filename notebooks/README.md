# Giải thích chi tiết các notebook

Tài liệu cho cả nhóm: mỗi notebook làm gì, vì sao chọn cách làm đó, các con số (tham số và kết quả) có ý nghĩa gì,
và nếu đổi thì điều gì xảy ra. README gốc là bản tóm tắt; README trong từng thư mục mô hình có thêm phần
công trình liên quan và tài liệu tham khảo.

Mục lục

1. [Toàn cảnh](#1-toàn-cảnh)
2. [Khái niệm dùng chung](#2-khái-niệm-dùng-chung): chia tập, 2 cách chia, độ đo, std bootstrap, mask
3. [`preprocessing.ipynb`](#3-preprocessingipynb)
4. [3 notebook SVM](#4-ba-notebook-svm)
5. [`resnet18.ipynb`](#5-resnet18ipynb)
6. [`compare.ipynb`](#6-compareipynb)
7. [Muốn thay đổi thì phải chạy lại gì](#7-muốn-thay-đổi-thì-phải-chạy-lại-gì)
8. [Câu hỏi thường gặp](#8-câu-hỏi-thường-gặp)
9. [Thuật ngữ](#9-thuật-ngữ)
10. [Bảng tổng hợp tham số và lý do chọn](#10-bảng-tổng-hợp-tham-số-và-lý-do-chọn) (cho báo cáo)

---

## 1. Toàn cảnh

```
3 dataset gốc (Kaggle Input)
      │
      ▼
preprocessing.ipynb ──► banana_preprocessed/  (ảnh 224×224, mask, manifest.csv)   ← chạy 1 lần, tạo Kaggle Dataset
      │
      ├──► svm_color.ipynb      ─┐
      ├──► svm_hog.ipynb        ─┤
      ├──► svm_hog_color.ipynb  ─┼─► mỗi notebook lưu results.csv (cùng định dạng)
      └──► resnet18.ipynb       ─┘
                                  │
                                  ▼
                          compare.ipynb ──► bảng + biểu đồ cho slide
```

- **Mọi code nằm trong notebook.** Không có file `.py`. Notebook nào cũng tự chạy được sau khi import lên Kaggle.
- **Tham số nằm ở cell đầu** (mục *1. Tham số*, biến viết hoa). Muốn đổi cấu hình thì chỉ sửa ở đó.
- **Mục "Hàm dùng chung"** (đọc ảnh, tính độ đo, vẽ ma trận nhầm lẫn) giống hệt nhau ở 4 notebook mô hình, để
  `results.csv` có cùng định dạng. Sửa ở một notebook thì phải sửa ở cả 4 (và `compare` nếu đụng `summary_table`
  hay `plot_confusion`).
- `eda.ipynb` là notebook khám phá dữ liệu ban đầu, không nằm trong luồng trên. Mục 1–9 khảo sát dữ liệu **thô** bằng
  dHash 64 bit (ngưỡng lỏng, chỉ để khảo sát sơ bộ). Mục 10 so sánh 6 hàm hash, là căn cứ để `preprocessing` dùng
  pHash 256 bit (xem 3.2, bước 2). Số liệu loại trùng **chính thức** lấy từ `preprocessing`, không lấy từ EDA.

Thứ tự chạy: `preprocessing` → 4 notebook mô hình (độc lập, chạy song song được) → `compare`.

---

## 2. Khái niệm dùng chung

### 2.1. Bốn lớp và nhãn

`CLASS_NAMES = ["Unripe", "Half_Ripe", "Ripe", "Overripe"]`, vị trí trong list là nhãn số `label_idx` (0..3).
Ba dataset đặt tên nhãn khác nhau (vd. `Green`, `Semi-ripe`, `Class A`), nên `LABEL_MAP` trong `preprocessing` ánh xạ
về 4 nhãn chung. Ánh xạ này là **xấp xỉ**, nhất là Class A–D của BananaRipeness_GitHub. Đây là một nguồn lỗi
không tránh được, nên cần ghi rõ khi báo cáo.

### 2.2. Vì sao chia theo nhóm, không chia ngẫu nhiên từng ảnh

Nếu 2 ảnh gần như giống nhau (chụp liên tiếp, cùng 1 quả ở 4 góc) mà 1 ảnh nằm ở train, 1 ảnh nằm ở test, thì mô hình
chỉ cần "nhớ" ảnh train là đoán đúng ảnh test. Khi đó điểm test cao giả tạo. Lỗi này gọi là **rò rỉ dữ liệu**.

Vì vậy `preprocessing` gom ảnh thành **nhóm** và cả nhóm luôn nằm trong cùng 1 tập. Hai ảnh cùng nhóm khi:

- pHash khác nhau ≤ `GROUP_THR` = 24 bit (trông gần giống nhau), **hoặc**
- là 2 góc chụp của cùng 1 quả BananaID (BananaID chụp mỗi quả 4 góc: Top / Bottom / Left / Right).

BananaImageBD và BananaRipeness_GitHub không ghi ID quả trong tên file, nên chỉ tách được ảnh gần trùng.
Nếu 2 dataset này có nhiều ảnh cùng 1 quả nhưng chụp khác nhau rõ rệt, chúng vẫn có thể nằm ở 2 tập khác nhau.

### 2.3. Train / val / test: tỉ lệ 70 / 15 / 15 %

Tỉ lệ đặt ở tham số `SPLIT_RATIO = {"train": 0.70, "val": 0.15, "test": 0.15}` của `preprocessing`.

| Tập | Dùng để | Không được dùng để |
|---|---|---|
| **train** (70 %) | Học mô hình. Riêng SVM: chia tiếp thành 5 fold CV để chọn `C` | |
| **val** (15 %) | Chọn **cấu hình** (mask hay không, gray hay rgb, seed / epoch của ResNet) | Báo cáo kết quả cuối |
| **test** (15 %) | **Chỉ báo cáo**, nhìn đúng 1 lần ở cuối | Chọn bất cứ thứ gì |
| **external** | Kiểm định ngoài (chỉ có ở cách chia `external`, xem 2.4) | Chọn bất cứ thứ gì |

**Cách chia ra đúng tỉ lệ khi phải chia theo nhóm:** muốn chia theo nhóm và phân tầng cùng lúc thì phải dùng
`StratifiedGroupKFold`. Công cụ này chỉ chia được thành các phần **bằng nhau**, không nhận tỉ lệ tuỳ ý như
`train_test_split(test_size=0.15)`. Vì vậy `split_train_val_test` làm như sau:

1. Chia toàn bộ ảnh thành **20 phần bằng nhau** (mỗi phần ~5 %), theo nhóm và phân tầng theo (nhãn × dataset).
2. Gán phần theo tỉ lệ: 15 % × 20 = 3 phần cho **test**, 3 phần tiếp theo cho **val**, 14 phần còn lại cho **train**.

Vì vậy mỗi tỉ lệ trong `SPLIT_RATIO` phải là **bội của 0.05** (0.70, 0.15, 0.10, ...) và tổng phải bằng 1. Nhập sai thì
notebook báo lỗi ngay. Cả nhóm ảnh phải nằm cùng 1 tập, nên số ảnh thật có thể lệch nhẹ; notebook in tỉ lệ thực tế
sau khi chia. Thử trên dữ liệu cỡ thật (~6.300 ảnh), kết quả ra đúng 70.0 / 15.0 / 15.0 %, và mỗi tầng (nhãn × dataset)
có 14–16 % ảnh nằm ở test.

**Vì sao 70 / 15 / 15 mà không phải 80 / 10 / 10:**

- Có khoảng 6.000 ảnh (6.275 trước khi loại trùng), mỗi tập val / test vào khoảng 900 ảnh, tức ~200 ảnh mỗi lớp.
  Tập nhỏ hơn thì điểm số dao động nhiều, std bootstrap (2.6) lớn lên, và khó nói mô hình A tốt hơn B.
- Phân tầng theo (nhãn × dataset) có 12 tầng. Tầng nhỏ nhất chỉ khoảng 200 ảnh, nên lấy 10 % làm test sẽ chỉ còn
  ~20 ảnh cho tầng đó.
- Train 70 % vẫn đủ cho SVM, và ResNet18 bắt đầu từ trọng số ImageNet nên không cần quá nhiều ảnh.

**Nếu đổi:** sửa `SPLIT_RATIO` (vd. `{"train": 0.80, "val": 0.10, "test": 0.10}`), rồi chạy lại `preprocessing` và
cả 4 mô hình. Train lớn hơn thì mô hình học tốt hơn một chút, nhưng điểm test dao động nhiều hơn.

**5 fold CV trên train** (`cv_fold_mixed`, `cv_fold_external`; ảnh không thuộc train có giá trị -1): SVM dùng để chọn
`C` mà không phải đụng tới val. Fold cũng chia theo nhóm, nên chọn `C` không bị rò rỉ.

### 2.4. Hai cách chia: `mixed` và `external`

| Cách chia | Cột trong manifest | Ý nghĩa |
|---|---|---|
| `mixed` | `split_mixed` | Train / val / test lấy từ cả 3 dataset. Test **cùng miền** với train: cùng kiểu máy chụp, nền, ánh sáng |
| `external` | `split_external` | BananaImageBD để riêng làm tập `external`. Train / val / test chỉ lấy từ 2 dataset còn lại |

`external` trả lời câu hỏi: **mô hình còn đúng không khi gặp ảnh từ nguồn hoàn toàn khác** (điện thoại, Bangladesh,
giống chuối khác)? Điểm external thường **thấp hơn nhiều** so với test. Khoảng chênh đó cho biết mô hình đã học đặc điểm
thật của độ chín, hay học "tắt" theo nền và máy chụp của dataset.

Nhóm nào có dù chỉ 1 ảnh BananaImageBD thì cả nhóm chuyển sang `external`, để không rò rỉ.

### 2.5. Độ đo

| Độ đo | Ý nghĩa | Vì sao dùng |
|---|---|---|
| `accuracy` | Tỉ lệ ảnh đoán đúng | Dễ hiểu, nhưng bị lớp đông ảnh chi phối |
| `precision_macro` | Trung bình 4 lớp của: trong các ảnh đoán là lớp X, bao nhiêu % đúng là X | |
| `recall_macro` | Trung bình 4 lớp của: trong các ảnh thật là lớp X, bao nhiêu % được đoán đúng | |
| **`f1_macro`** | Trung bình 4 lớp của F1 = trung bình điều hoà của precision và recall | **Độ đo chính**: mỗi lớp nặng như nhau, mô hình bỏ qua 1 lớp sẽ bị phạt rõ |
| `f1_<lớp>` | F1 riêng từng lớp | Biết lớp nào khó (thường là Half_Ripe và Ripe) |
| `cm` | Ma trận nhầm lẫn 4 × 4 (JSON): hàng = nhãn thật, cột = nhãn đoán | Biết mô hình nhầm lớp nào thành lớp nào |

"Macro" là trung bình đều các lớp, không theo số ảnh. Lớp nào không có ảnh nào trong tập đánh giá thì bỏ khỏi trung bình.

Trong hình ma trận nhầm lẫn (`plot_confusion`), mỗi ô ghi **tỉ lệ theo hàng** (= recall của lớp đó) và số ảnh trong
ngoặc. Đường chéo càng đậm càng tốt; ô đậm ngoài đường chéo là cặp lớp hay bị nhầm.

### 2.6. Độ lệch chuẩn bootstrap (`*_std`) và cách đọc "0.850 ± 0.015"

Tập test chỉ là **một mẫu** trong vô số ảnh chuối có thể gặp. Lấy một tập test khác cùng cỡ thì điểm sẽ hơi khác.
Bootstrap ước lượng mức dao động đó:

1. Bốc ngẫu nhiên **có hoàn lại** n ảnh từ tập test n ảnh (có ảnh bị bốc 2 lần, có ảnh không được bốc).
2. Tính lại độ đo trên mẫu đó. Lặp 1000 lần.
3. Độ lệch chuẩn của 1000 giá trị là `*_std`.

Cách đọc: "macro-F1 0.850 ± 0.015" nghĩa là nếu đổi sang tập test khác cùng cỡ, điểm thường dao động trong khoảng
0.835–0.865. Hai mô hình chênh nhau **ít hơn khoảng 1 std thì coi như ngang nhau**. Đừng kết luận "A tốt hơn B" chỉ vì
hơn 0.005.

Bootstrap chỉ đo dao động **do tập test**, không đo dao động **do huấn luyện**. Với ResNet18, dao động do huấn luyện
(khởi tạo, thứ tự batch) được đo riêng bằng std giữa 3 seed.

Hàm `bootstrap_std` tính cả 1000 lần cùng lúc bằng numpy, ra kết quả giống hệt gọi `scores` 1000 lần nhưng nhanh hơn
khoảng 100 lần.

### 2.7. Mask: có mask và không mask

`preprocessing` tạo cho mỗi ảnh 1 **mask** (True = pixel thuộc quả chuối) bằng ngưỡng Otsu (mục 3, bước 6).

- **Có mask** (`use_mask=True`): đặc trưng chỉ tính trên pixel vỏ chuối. Với HOG, nền được tô trắng; với ResNet18,
  nền được tô đen. Mô hình không thể dựa vào nền.
- **Không mask** (`use_mask=False`): dùng cả ảnh, kể cả nền.

`preprocessing` lưu **ảnh đầy đủ và mask riêng** (`images/`, `masks/`). Việc tô nền / lọc pixel làm trong từng notebook
mô hình, nên **một bản preprocessing dùng cho cả hai chế độ**, không cần chạy lại khi đổi chế độ.

Cả **4 notebook mô hình** đều train hai chế độ (`USE_MASK = [True, False]`), giữ nguyên mọi thứ khác (tập, seed, tham số),
nên khác biệt giữa hai cột chỉ do tách nền. Mỗi notebook in bảng so sánh; `compare` gộp thành 1 bảng cho cả 4 mô hình
(cột `delta = mask − nomask`). Nếu **không mask** tốt hơn hẳn ở test nhưng tệ hơn ở external, nhiều khả năng mô hình đang
dùng nền (đặc trưng riêng của từng dataset) chứ không dùng vỏ chuối. Với ResNet18, Grad-CAM trên mô hình không mask
(mục 5) cho thấy thêm mạng nhìn vào đâu.

Khi đã kết luận được chế độ nào tốt hơn, các thử nghiệm sau chỉ cần sửa `USE_MASK = [True]` (hoặc `[False]`) ở mục
*Tham số* của từng notebook, số lần chạy giảm một nửa. Bảng so sánh có / không mask khi đó tự bỏ qua.

---

## 3. `preprocessing.ipynb`

**Mục đích:** biến 3 dataset gốc (khác kích thước, khác cách đặt tên, có ảnh trùng) thành **một** bộ dữ liệu sạch, dùng
chung cho cả nhóm: ảnh 224 × 224, mask, và `manifest.csv` ghi nhãn, nhóm, tập của từng ảnh.

**Chạy 1 lần** cho cả nhóm, Save Version → New Dataset. Mọi notebook mô hình đọc cùng bộ dữ liệu này, nên kết quả
so sánh được với nhau.

### 3.1. Tham số

| Tham số | Giá trị | Ý nghĩa | Nếu đổi |
|---|---|---|---|
| `DATASET_DIRS` | 3 đường dẫn | Thư mục gốc của 3 dataset (cột Input bên phải Kaggle) | Phải đúng thư mục chứa các thư mục nhãn |
| `OUTPUT_DIR` | `/kaggle/working/banana_preprocessed` | Nơi lưu kết quả | |
| `IMAGE_SIZE` | 224 | Cạnh ảnh lưu ra | 224 là kích thước ResNet18 học trên ImageNet. Nhỏ hơn thì nhanh hơn nhưng mất chi tiết vỏ (đốm nhỏ); lớn hơn thì chậm, ResNet không được lợi nhiều |
| `DUP_THR` | 10 (bit) | pHash khác ≤ 10 / 256 bit (3,9 %) **và cùng nhãn** → coi là bản sao, giữ 1 ảnh | Tăng: xoá nhiều hơn, có thể xoá nhầm ảnh khác nhau thật. Giảm: giữ lại bản sao, dữ liệu "phồng" |
| `GROUP_THR` | 24 (bit) | pHash khác ≤ 24 / 256 bit (9,4 %, bất kể nhãn) → cùng nhóm, bắt buộc cùng tập | Tăng: nhóm to hơn, chống rò rỉ chặt hơn, nhưng chia tập kém cân bằng. Giảm: dễ rò rỉ |
| `SWEEP_BITS` | 4, 6, …, 40 (bit) | Các ngưỡng để in bảng kiểm tra `threshold_sweep.csv` trên dữ liệu thật | Chỉ để kiểm tra, không đổi kết quả |
| `EXTERNAL_DATASET` | `BananaImageBD` | Dataset làm kiểm định ngoài | Đổi sang dataset khác thì câu hỏi "tổng quát hoá" đổi theo |
| `SPLIT_RATIO` | 0.70 / 0.15 / 0.15 | Tỉ lệ train / val / test (xem 2.3) | Mỗi số là bội của 0.05, tổng = 1. Đổi thì phải chạy lại cả 4 mô hình |
| `SEED` | 42 | Cố định ngẫu nhiên khi chia tập | Đổi seed → tập train / val / test khác, kết quả mọi mô hình đổi theo |

Hai ngưỡng 10 và 24 bit chọn theo phân bố khoảng cách pHash đo ở `eda.ipynb` mục 10 (xem 3.2, bước 2): bản sao
tập trung dưới 4 % số bit, còn ảnh khác nhau hầu như đều trên 15 % (1 % cặp gần nhất vẫn cách 37,5 %). 10 bit (3,9 %)
bắt gần hết bản sao; 24 bit (9,4 %) rộng hơn để gom nhóm mà vẫn cách xa vùng ảnh khác nhau. Bảng
`threshold_sweep.csv` (in ra khi chạy) kiểm tra lại 2 ngưỡng trên dữ liệu thật; nên mở thêm `cross_label_pairs.csv`
và vài nhóm lớn để xem bằng mắt.

### 3.2. Sáu bước

**Bước 1: Thu thập** (`collect_images`)
- Quét mọi file ảnh (`IMAGE_EXTS`) trong 3 thư mục. Nhãn = tên thư mục chứa ảnh, ánh xạ qua `LABEL_MAP`.
- Bỏ thư mục chứa `augmented`, `augmentation`, `synthetic`, `varying illumination` (`EXCLUDED_DIRS`).
  **Vì sao:** ảnh tăng cường / tổng hợp là bản biến đổi của ảnh gốc. Để chúng ở test là rò rỉ, còn để ở train thì
  không so được với các nghiên cứu khác. Mô hình tự tăng cường dữ liệu khi cần (ResNet18).
- Thư mục có tên không nằm trong `LABEL_MAP` thì bỏ qua.

**Bước 2: Vân tay** (`phash`, `fingerprint`)
- **MD5** của file: 2 file giống nhau từng byte thì MD5 giống nhau.
- **pHash 16 × 16 = 256 bit** (perceptual hash): ảnh xám thu về 64 × 64 → biến đổi DCT 2 chiều → giữ 16 × 16 hệ số
  tần số thấp (bố cục sáng tối tổng thể) → mỗi bit = hệ số lớn hơn trung vị. Hai ảnh trông giống nhau (resize, nén
  lại, chỉnh sáng) thì chỉ khác vài bit; số bit khác nhau gọi là khoảng cách Hamming.
- **Vì sao pHash 256 bit** (`eda.ipynb` mục 10, kết quả lưu ở `hash_compare/`): so 6 hash phổ biến trên đáp án biết
  trước: 400 ảnh thật × 7 phép nhân bản (thu nhỏ, nén JPEG, chỉnh sáng / tương phản, mờ, cắt viền 5 %, thu nhỏ + nén)
  và 20 000 cặp ảnh khác nhau cùng dataset, cùng nhãn. So ở cùng mức bắt 95 % bản sao:

  | Hash | AUC | Ảnh khác bị coi nhầm là trùng (FPR) | Bản sao: trung vị | Ảnh khác: 1 % gần nhất |
  |---|---|---|---|---|
  | **pHash-256** (đang dùng) | 0,999 | **0,24 %** | 0,8 % bit | 37,5 % bit |
  | pHash-64 | 0,9995 | 0,30 % | 0 % | 21,9 % |
  | dHash-64 | 0,998 | 1,50 % | 1,6 % | 14,1 % |
  | dHash-256 (bản preprocessing đầu) | 0,994 | 4,79 % | 2,3 % | 16,4 % |
  | aHash-64 | 0,994 | 5,32 % | 0 % | 4,7 % |
  | aHash-256 | 0,993 | 5,77 % | 0 % | 5,9 % |

  pHash tách bản sao với ảnh khác tốt nhất: giữa 2 phân bố có khoảng trống rộng (bản sao gần 0, ảnh khác từ khoảng
  15 % trở lên), nên đặt được ngưỡng vừa bắt gần hết bản sao vừa không xoá nhầm. Chọn 256 bit thay vì 64 bit vì
  khoảng trống rộng hơn (ảnh khác gần nhất cách 37,5 % so với 21,9 %), an toàn hơn khi chọn ngưỡng. Giải thích có thể (chưa kiểm
  chứng riêng): DCT giữ phần tần số thấp (hình dạng, bố cục sáng tối), ít đổi khi ảnh bị nén hay đổi kích thước; còn
  dHash / aHash so từng pixel của ảnh thu nhỏ, nên trên nền đồng màu (nền trắng / xám của ảnh chuối) nhiều bit dễ lật.
- **So với quy tắc cũ** (cùng mục 10, áp lên dữ liệu thật): dHash 64 bit ≤ 6 bit (EDA ban đầu) coi 15 251 cặp là trùng,
  trong đó 54,9 % khác nhãn và 97,4 % cặp BananaID là 2 quả khác nhau, tức gộp nhầm hàng loạt. dHash 256 bit (bản
  preprocessing đầu) gần như không xoá nhầm nhưng chỉ bắt 51,6 % bản sao ở ≤ 6 bit.
- **Hạn chế:** cả 6 hash đều phụ thuộc vị trí, nên ảnh bị **cắt viền** chỉ bắt được khoảng 67–71 %. Ảnh tăng cường
  (lật, xoay, cắt) đã bị loại ở bước 1 nên ảnh hưởng không lớn.
- **Kiểm tra trên dữ liệu thật** (preprocessing v2, bảng `threshold_sweep.csv`, 6 274 ảnh):
  - Ở `DUP_THR` = 10 bit: 198 cặp gần trùng, **0 cặp** là 2 quả BananaID khác nhau (không xoá nhầm). Quy tắc cũ
    dHash 256 bit ≤ 6 bit chỉ tìm được 42 cặp (đếm ở `eda.ipynb` mục 10, có tính cả cặp trùng MD5, nên chỉ so được
    mức độ): pHash bắt nhiều bản sao hơn hẳn mà không xoá nhầm.
  - Ở `GROUP_THR` = 24 bit: 265 cặp, 7 cặp BananaID khác quả; chấp nhận được vì gom nhóm chỉ bắt 2 ảnh nằm cùng tập,
    không xoá. pHash bắt đầu nối nhầm từ khoảng 32–40 bit (khác quả 19 → 56, khác nhãn lên 13,4 %), nên 2 ngưỡng nằm
    dưới điểm đó, khớp với `eda.ipynb` (ảnh khác nhau bắt đầu từ khoảng 15 % số bit).
  - Không có cặp trùng nào giữa 2 dataset khác nhau, ở mọi ngưỡng đến 40 bit.
  - Tỉ lệ cặp khác nhãn đứng yên khoảng 8–10 % từ 4 đến 32 bit (kể cả ảnh gần như y hệt), nên đó là **nhãn gốc không
    nhất quán**, không phải lỗi hash: 17 cặp gần giống khác nhãn (`cross_label_pairs.csv`) đều thuộc dataset GitHub,
    Half_Ripe với Ripe (Class B với Class C), cách nhau 2–10 bit. Các ảnh này được giữ lại và luôn chung 1 tập.

**Kết luận dùng cho báo cáo:**

> Trên ảnh chuối của 3 dataset, pHash 256 bit tách bản sao với ảnh khác tốt hơn dHash 256 bit (FPR 0,24 % so với
> 4,79 % ở cùng mức bắt 95 % bản sao; AUC 0,999 so với 0,994), với chi phí tính toán tương đương (khoảng 0,2 ms / ảnh).
> Vì vậy nhóm dùng pHash 256 bit để lọc trùng: ≤ 10 bit để loại trùng, ≤ 24 bit để gom nhóm chống rò rỉ.

Giới hạn của kết luận: "tốt hơn" là cho bài toán này (ảnh 1 quả chuối trên nền trơn, các kiểu nhân bản đã mô phỏng:
thu nhỏ, nén, chỉnh sáng / tương phản, mờ), không phải kết luận chung cho mọi loại ảnh; cả 2 hash đều yếu như nhau với
ảnh bị cắt viền; mẫu ảnh khác chỉ có 20 000 cặp nên không đo được tỉ lệ nhầm nhỏ hơn khoảng 0,005 %.

**Bước 3: Loại trùng** (`remove_duplicates`), theo thứ tự:
- a. Cùng MD5 nhưng **khác nhãn** → bỏ **tất cả**: cùng 1 ảnh mà mang 2 nhãn thì không biết nhãn nào đúng.
- b. Cùng MD5, cùng nhãn → giữ 1.
- c. pHash khác ≤ `DUP_THR` bit, cùng nhãn → mỗi cụm giữ ảnh **độ phân giải lớn nhất**.
- d. pHash gần giống nhưng **khác nhãn** → **không** tự xoá (có thể là 2 quả khác nhau thật), chỉ ghi vào
  `cross_label_pairs.csv` để xem tay.

**Bước 4: Gom nhóm** (`fruit_id`, `make_groups`)
- Lấy ID quả BananaID từ tên file `<Giống>_<Nhãn>_<Góc>_<ID>` (vd. `Saba_Overripe_Bottom_0010`).
- Nối mọi cặp có pHash khác ≤ `GROUP_THR` bit và mọi ảnh cùng ID quả, rồi lấy **thành phần liên thông**:
  A gần B, B gần C thì A, B, C cùng nhóm.

**Bước 5: Chia tập** (`split_train_val_test`, `cv_folds`, `check_no_leakage`)
- Chia theo nhóm theo `SPLIT_RATIO`, **phân tầng** theo (nhãn × dataset), để mỗi tập có tỉ lệ nhãn và dataset
  giống nhau (xem 2.3). Notebook in tỉ lệ thực tế của từng cách chia.
- Hai cách chia `mixed` / `external` (xem 2.4), và 5 fold CV trên train cho mỗi cách chia.
- `check_no_leakage` **dừng notebook** (assert) nếu 1 nhóm / 1 MD5 / 1 quả nằm ở 2 tập, hoặc nếu ảnh ngoài train có
  pHash gần (≤ `GROUP_THR`) một ảnh train. Bảng in ra có cột `bit_gan_train_nhat`: số bit của cặp gần nhất giữa
  tập đó và train. Số này phải lớn hơn `GROUP_THR` (24).

**Bước 6: Ảnh và mask** (`pad_square`, `otsu_mask`, `save_image_and_mask`)
- **Pad vuông** bằng lặp pixel biên (`BORDER_REPLICATE`) rồi resize 224 × 224 (`INTER_AREA`).
  **Vì sao không resize thẳng:** ảnh 384 × 256 resize thẳng về vuông sẽ làm quả chuối bị bóp méo. Pad bằng pixel biên
  thay vì viền đen để không tạo cạnh giả.
- **Mask Otsu trên kênh S (độ bão hoà, HSV):**
  1. Làm mờ Gauss 5 × 5 để bớt nhiễu.
  2. Otsu tự chọn ngưỡng chia S thành 2 nhóm. **Vì sao kênh S:** nền các dataset chủ yếu trắng / xám (S thấp), còn
     vỏ chuối xanh / vàng / nâu có S cao. Dùng kênh xám thì nền trắng và vỏ vàng sáng khó tách.
  3. Mở (xoá đốm nhiễu ở nền) rồi đóng (lấp khe nhỏ trên vỏ), nhân elip 5 × 5.
  4. Giữ các vùng liên thông ≥ 10 % vùng lớn nhất (bỏ mảnh vụn, vẫn giữ được nhiều quả trong 1 ảnh).
  5. Lấp lỗ bên trong (đốm thâm có S thấp bị Otsu coi là nền).
  6. Mask chiếm < 2 % hoặc > 95 % ảnh → coi là **thất bại**, dùng cả ảnh (`mask_failed = True`).
- `hue`: hue trung bình (độ) của pixel đủ màu (S > 60, V > 50) trong mask, dùng để kiểm tra nhãn.

**Cơ sở của ngưỡng Otsu (để trích dẫn trong báo cáo)**

Nhóm **không tự cài** Otsu: dùng hàm có sẵn `cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)` của
OpenCV [Bradski, 2000]. Thuật toán là của Otsu (1979):

- Histogram mức xám (ở đây là kênh S, 256 mức) được chuẩn hoá thành xác suất `p_i`. Ngưỡng `t` chia pixel thành
  2 lớp: nền (`i ≤ t`) và vật (`i > t`), có tỉ lệ `ω₀(t), ω₁(t)` và trung bình `μ₀(t), μ₁(t)`.
- Otsu chọn `t*` làm **cực đại phương sai giữa hai lớp**:
  `σ_B²(t) = ω₀(t) · ω₁(t) · [μ₀(t) − μ₁(t)]²`.
- Vì `σ_W²(t) + σ_B²(t) = σ_T²` (phương sai toàn ảnh, không đổi theo `t`), cực đại `σ_B²` **tương đương** cực tiểu
  phương sai trong từng lớp `σ_W²`. Otsu chứng minh điều này trong bài báo gốc. Đây cũng chính là phân cụm 2 nhóm
  tối ưu (kiểu k-means với k = 2) trên histogram 1 chiều.
- OpenCV thử **mọi** ngưỡng 0..255 và lấy ngưỡng có `σ_B²` lớn nhất, nên kết quả là **tối ưu toàn cục** theo tiêu chí
  trên, không phụ thuộc khởi tạo, không có tham số.

**Giới hạn (nên nói trong báo cáo):** "tối ưu" là tối ưu theo tiêu chí phương sai, **không** đảm bảo tách đúng quả.
Otsu hoạt động tốt khi histogram có **2 đỉnh** rõ (nền S thấp, vỏ S cao). Nó kém khi nền có màu (S cao), khi quả chiếm
rất ít diện tích, hoặc khi chiếu sáng không đều [Sezgin & Sankur, 2004]. Vì vậy notebook có thêm làm mờ, hình thái học,
lọc thành phần liên thông, lấp lỗ, ngưỡng diện tích 2–95 %, và kiểm tra bằng mắt (ảnh viền đỏ, mục 3.4).

| Bước | Hàm dùng | Trích dẫn |
|---|---|---|
| Làm mờ Gauss 5 × 5 | `cv2.GaussianBlur` | Gonzalez & Woods (2018), ch. 3; Bradski (2000) |
| Ngưỡng Otsu | `cv2.threshold(..., THRESH_OTSU)` | **Otsu (1979)**; Bradski (2000); khảo sát: Sezgin & Sankur (2004) |
| Mở / đóng, nhân elip | `cv2.morphologyEx`, `cv2.getStructuringElement` | Gonzalez & Woods (2018), ch. 9; Serra (1982) |
| Thành phần liên thông | `cv2.connectedComponentsWithStats` | Gonzalez & Woods (2018), ch. 9; Bradski (2000) |
| Lấp lỗ | `scipy.ndimage.binary_fill_holes` | Gonzalez & Woods (2018), ch. 9; Virtanen et al. (2020) |
| Đổi RGB → HSV | `cv2.cvtColor(..., COLOR_RGB2HSV)` | Smith (1978) |

Danh sách đầy đủ (số thứ tự [1], [10], [15], [16], [17]) ở mục *Tài liệu tham khảo* của `README.md` gốc.

### 3.3. Output

```
banana_preprocessed/
  manifest.csv            1 dòng = 1 ảnh (các cột ở dưới)
  removed.csv             ảnh bị loại và lý do (bước 3)
  cross_label_pairs.csv   cặp gần giống khác nhãn, cần xem tay
  images/<dataset>/<nhãn>/<image_id>.png
  masks/<dataset>/<nhãn>/<image_id>.png
```

| Cột manifest | Ý nghĩa |
|---|---|
| `image_id` | `<dataset>_<12 ký tự đầu MD5>`, duy nhất |
| `dataset`, `label`, `label_idx`, `raw_label` | Dataset gốc, nhãn chung (chữ / số), nhãn gốc |
| `image_path`, `mask_path` | Đường dẫn **tương đối** (để chuyển thư mục vẫn dùng được; `load_manifest` ghép thành đường dẫn đầy đủ) |
| `group`, `fruit_id` | Nhóm (bước 4), ID quả (chỉ BananaID) |
| `split_mixed`, `cv_fold_mixed` | Tập và fold của cách chia mixed |
| `split_external`, `cv_fold_external` | Tập và fold của cách chia external |
| `mask_area`, `mask_failed`, `hue` | Tỉ lệ diện tích mask, mask có thất bại không, hue trung bình |
| `md5`, `w`, `h`, `src_path` | MD5, kích thước gốc, đường dẫn file gốc |

### 3.4. Đọc các bảng kiểm tra cuối notebook

| Bảng | Kỳ vọng | Nếu không đúng |
|---|---|---|
| Số ảnh theo dataset × nhãn | Không lớp nào quá ít | Kiểm tra `LABEL_MAP`, đường dẫn |
| Kiểm tra ngưỡng (`threshold_sweep.csv`) | Ở `DUP_THR`: `khac_nhan_pct` thấp, `bananaid_khac_qua` ≈ 0. Ở `GROUP_THR`: vài cặp khác quả là chấp nhận được (chỉ gom, không xoá) | `so_cap` / `khac_nhan_pct` tăng vọt ở ngưỡng thấp hơn → hạ ngưỡng tương ứng rồi chạy lại |
| Ảnh bị loại theo lý do | Loại trùng vài phần trăm | Loại quá nhiều → `DUP_THR` quá lớn hoặc dataset có nhiều bản sao |
| Cặp gần giống khác nhãn | Ít, và nên mở xem vài cặp | Nhiều → nhãn gốc mâu thuẫn, ghi vào báo cáo |
| Chia theo quả | "Số tập tối đa của 1 quả" = 1 | > 1 là rò rỉ (notebook đã assert, nên không thể xảy ra) |
| Hue trung bình | **Giảm dần** từ Unripe sang Overripe ở mỗi dataset (xanh → vàng → nâu) | Không giảm → ánh xạ nhãn hoặc mask có vấn đề |
| Tỉ lệ mask thất bại | Gần 0 | Cao ở dataset nào thì nền dataset đó có màu, Otsu trên S không tách được |
| Ảnh mẫu viền đỏ | Viền ôm sát quả | Viền ôm cả bóng / nền → mask kém, ảnh hưởng chế độ "có mask" |

---

## 4. Ba notebook SVM

### 4.1. Ba mô hình trả lời 3 câu hỏi

| Notebook | Khối đặc trưng | Số chiều | Câu hỏi |
|---|---|---|---|
| `svm_color` | histogram 3D HSV | 1728 | Chỉ dùng màu thì được bao nhiêu? |
| `svm_hog` | HOG (ảnh xám) | 1764 | Chỉ dùng hình dạng / kết cấu thì được bao nhiêu? |
| `svm_hog_color` | HOG + histogram 3D HSV | 3492 | Ghép màu và hình dạng có tốt hơn từng loại không? |

Cả 3 notebook có **cùng bố cục và cùng cách huấn luyện**, chỉ khác phần đặc trưng. Đây là thí nghiệm **bóc tách**
(ablation): mỗi lần thêm 1 khối, nên chênh lệch điểm cho biết khối đó đóng góp bao nhiêu.

Bố cục: 1. Tham số → 2. Hàm dùng chung → 3. Đọc dữ liệu → 4. Đặc trưng → 5. Huấn luyện → 6. Kết quả →
7. Cấu hình tốt nhất (theo val) → 8. Xem ảnh test bị nhầm.

**Kích thước ảnh của mọi notebook SVM:** ảnh và mask 224 × 224 của `preprocessing` được thu về **128 × 128**
(`SVM_SIZE`) ngay khi đọc (`read_small`: ảnh `INTER_AREA`, mask `INTER_NEAREST`). Mọi khối đặc trưng (HSV, HOG)
dùng chung ảnh 128 này, nên 3 notebook SVM so được với nhau trên cùng một đầu vào (xem 10.1).

### 4.2. Đặc trưng màu: histogram 3D HSV (`svm_color`, `svm_hog_color`)

- **Vì sao HSV, không phải RGB:** độ chín thể hiện chủ yếu ở **sắc độ** (xanh → vàng → nâu). HSV tách sắc độ (H) khỏi
  độ sáng (V), nên ảnh chụp sáng hay tối không làm đổi H nhiều. Với RGB, ánh sáng đổi thì cả 3 kênh đều đổi.
- `cv2.COLOR_RGB2HSV_FULL`: H dùng đủ 0..255 (thay vì 0..179), nên chia 12 khoảng đều được, mỗi khoảng H rộng 30°.
- **Histogram 3D** (12 × 12 × 12 = 1728 ô) đếm theo **tổ hợp** (h, s, v), không phải 3 histogram riêng. Vì vậy nó phân
  biệt được "vàng sáng" (vỏ chín) với "vàng tối" (đốm nâu), điều 3 histogram riêng không làm được.
- Chuẩn hoá tổng = 1, nên ảnh hay mask to nhỏ khác nhau vẫn so được.
- Notebook in "tỉ lệ ô luôn bằng 0": phần lớn tổ hợp màu không bao giờ xuất hiện trên vỏ chuối (vd. tím), nên vector rất thưa.

| Tham số | Giá trị | Nếu đổi |
|---|---|---|
| `HSV_BINS` | 12 | Số chiều = bins³. 8 → 512 chiều: thô hơn, ít overfit. 16 → 4096 chiều: mịn hơn nhưng thưa hơn, cần nhiều ảnh hơn |

### 4.3. Đặc trưng hình dạng: HOG (`svm_hog`, `svm_hog_color`)

HOG (Dalal & Triggs, 2005) mô tả ảnh bằng **hướng của các cạnh** trong từng ô nhỏ:

1. Ảnh đã là 128 × 128 (`SVM_SIZE`); tô trắng nền ngoài mask (nếu dùng mask).
2. Tính gradient (độ lớn, hướng) ở mỗi pixel.
3. Chia ảnh thành cell 16 × 16 → lưới 8 × 8 cell. Mỗi cell lập histogram 9 hướng (0–180°), mỗi pixel góp phiếu bằng
   độ lớn gradient.
4. Gộp 2 × 2 cell thành 1 block, chuẩn hoá L2-Hys (bớt ảnh hưởng của độ sáng / tương phản).
   Có 7 × 7 block chồng nhau → 7 × 7 × 4 × 9 = **1764 chiều**.

- **HOG chỉ tính trên ảnh xám**, đúng với HOG trong môn học: `cv2.cvtColor(..., COLOR_RGB2GRAY)`,
  Y = 0.299 R + 0.587 G + 0.114 B (ITU-R BT.601).
  Thông tin màu do khối HSV đảm nhận (`svm_hog_color`).
- **Vì sao 128:** HOG phụ thuộc vị trí cell, nên mọi ảnh phải cùng kích thước. 128 đủ thấy đốm và vết nhăn mà
  vẫn nhanh.
- **Lưu ý:** HOG gần như **không mang thông tin màu**, nên một mình HOG khó phân biệt Unripe (xanh) với Ripe (vàng)
  khi hình dạng giống nhau. Điểm `svm_hog` thấp hơn `svm_color` là chuyện bình thường. Nó cho thấy màu là thông tin chính.

| Tham số | Giá trị | Nếu đổi |
|---|---|---|
| `SVM_SIZE` | 128 | Kích thước ảnh của **mọi** đặc trưng SVM. Lớn hơn → HOG thêm chi tiết, số chiều HOG tăng theo bình phương |
| `PIXELS_PER_CELL` | 16 | 8 → 15 × 15 block → 8100 chiều, chi tiết hơn nhưng nhạy với vị trí quả. 32 → rất thô |
| `ORIENTATIONS` | 9 | Số bin hướng; 9 là giá trị của bài báo gốc |
| `CELLS_PER_BLOCK` | 2 | Vùng chuẩn hoá; 2 × 2 là chuẩn |

### 4.4. Huấn luyện

```
X (đặc trưng) ──► StandardScaler ──► [BlockWeights] ──► LinearSVC(class_weight="balanced")
                                      chỉ khi ghép ≥ 2 khối
```

**`StandardScaler`:** đưa mỗi cột về trung bình 0, độ lệch chuẩn 1. SVM dựa vào khoảng cách, nên cột nào có thang đo
lớn sẽ lấn át nếu không chuẩn hoá. Scaler nằm **trong** Pipeline, nên trong mỗi fold CV nó chỉ học trên phần train
của fold đó, không rò rỉ.

**`BlockWeights` (cân bằng khối):** sau chuẩn hoá, mỗi cột đóng góp như nhau, nên khối nhiều chiều hơn sẽ đóng góp
nhiều hơn. `BlockWeights` nhân cột của khối b với `sqrt(D / (k · d_b))`:

- D = tổng số chiều, k = số khối, d_b = số chiều khối b.
- Sau khi nhân, mỗi khối đóng góp D / k vào bình phương khoảng cách, tức **ngang nhau**. Tổng vẫn bằng D như trước,
  nên dùng chung được 1 lưới `C`.
- `svm_hog_color` (D = 3492, k = 2): HOG nhân ≈ 0,995; histogram HSV ≈ 1,005. Hai khối gần bằng nhau nên bước này
  gần như không đổi gì; nó chỉ quan trọng khi ghép các khối có số chiều chênh nhau nhiều.
- Notebook chỉ có 1 khối thì không cần bước này (trọng số = 1).

**`LinearSVC` (SVM tuyến tính):** tìm siêu phẳng w·x + b tách các lớp với **margin lớn nhất**, cho phép một số điểm nằm
sai phía (soft-margin, squared hinge loss = mặc định của scikit-learn). 4 lớp → 4 siêu phẳng one-vs-rest (mỗi lớp với phần còn lại).

- **Vì sao tuyến tính, không dùng kernel RBF:** với vài nghìn chiều và vài nghìn ảnh, dữ liệu thường đã gần tách được
  bằng siêu phẳng. Mô hình tuyến tính nhanh, ít tham số cần chọn, ít overfit, và dễ giải thích.
- **Vì sao `LinearSVC` thay vì `SVC(kernel="linear")`:** cùng một mô hình, nhưng liblinear làm việc trực tiếp với w,
  không cần ma trận kernel giữa mọi cặp ảnh, nên nhanh hơn rất nhiều (chi tiết ngay dưới).
- `class_weight="balanced"`: lớp ít ảnh bị phạt nặng hơn khi đoán sai, để mô hình không bỏ qua lớp nhỏ.

**`LinearSVC` và `SVC(kernel="linear")` khác gì nhau**

"SVM tuyến tính" là **mô hình**; "SVC" (Support Vector Classifier) chỉ là tên lớp phân loại SVM trong scikit-learn.
Cả hai lớp dưới đây đều là SVM tuyến tính: cùng tìm siêu phẳng `w·x + b` có margin lớn nhất, soft-margin, tham số `C`
(Cortes & Vapnik, 1995). Khác nhau ở **cách giải** và vài chi tiết:

| | `SVC(kernel="linear")` | `LinearSVC` (đang dùng) |
|---|---|---|
| Thư viện | libsvm (Chang & Lin, 2011) | liblinear (Fan et al., 2008) |
| Cách giải | Bài toán đối ngẫu trên **ma trận kernel n × n** (tích vô hướng mọi cặp ảnh), thuật toán SMO | Làm việc **trực tiếp với w**, dual coordinate descent (Hsieh et al., 2008), không cần ma trận kernel |
| Thời gian | Tăng khoảng n² – n³ theo số ảnh n | Tăng gần tuyến tính theo n × số chiều |
| Nhiều lớp (4 lớp) | One-vs-one: 6 bộ phân loại | One-vs-rest: 4 bộ phân loại |
| Hệ số `b` | Không bị phạt | Bị phạt cùng `w` (coi `b` như thêm 1 chiều đặc trưng, `intercept_scaling`) |
| Loss mặc định | hinge | squared hinge (notebook giữ mặc định) |
| Lưu support vector | Có (`support_vectors_`) | Không |

Mỗi notebook SVM train khoảng 100 lần (5 giá trị `C` × 5 fold × 4 lần chạy, cộng lần train lại trên cả train), mỗi lần
vài nghìn ảnh × 1728–3492 chiều, nên `LinearSVC` nhanh hơn nhiều lần. Kết quả hai cách rất gần nhau; chênh lệch nhỏ chỉ
đến từ one-vs-one / one-vs-rest và việc phạt `b`. Trong báo cáo ghi: *SVM tuyến tính (soft-margin, squared hinge loss), cài đặt
bằng `LinearSVC` (liblinear)*.

**One-vs-rest và one-vs-one**

SVM gốc chỉ tách **2 lớp** (1 siêu phẳng). Với K = 4 lớp, phải ghép nhiều SVM 2 lớp:

| | One-vs-rest (OvR, `LinearSVC`) | One-vs-one (OvO, `SVC`) |
|---|---|---|
| Số bộ phân loại | K = **4**: Unripe vs (3 lớp còn lại), Half_Ripe vs (còn lại), ... | K(K−1)/2 = **6**: Unripe vs Half_Ripe, Unripe vs Ripe, ..., Ripe vs Overripe |
| Dữ liệu mỗi bộ | **Toàn bộ** ảnh train (1 lớp là dương, 3 lớp kia là âm) | Chỉ ảnh của **2 lớp** đó |
| Dự đoán | Tính 4 điểm `w_k·x + b_k`, chọn lớp có **điểm cao nhất** | 6 bộ **bỏ phiếu**, lớp nhiều phiếu nhất thắng |
| Ưu điểm | Ít mô hình, đơn giản, đọc trọng số `w_k` của từng lớp dễ | Mỗi bài toán nhỏ và cân bằng hơn; có bộ riêng cho cặp khó (Half_Ripe vs Ripe) |
| Nhược điểm | Mỗi bài toán lệch (1 lớp vs 3 lớp, `class_weight="balanced"` bù một phần); điểm của 4 bộ train riêng nên không hoàn toàn so được với nhau | Nhiều mô hình hơn (tăng theo K²); có thể hoà phiếu |

Với SVM có kernel, OvO thường nhanh hơn tổng thể vì thời gian giải tăng nhanh hơn tuyến tính theo n, và mỗi bộ OvO chỉ
dùng 1 phần dữ liệu. Với SVM tuyến tính (liblinear), OvR đủ nhanh và là mặc định. Ở bài này K = 4 nên hai cách cho kết
quả gần nhau. (Lưu ý: `SVC(decision_function_shape="ovr")` chỉ đổi **dạng đầu ra** cho giống OvR, bên trong vẫn train OvO.)

Trích dẫn: Cortes & Vapnik (1995) [5]; Fan et al. (2008) [18]; Chang & Lin (2011) [19]; Hsieh et al. (2008) [20];
so sánh các cách ghép nhiều lớp: Hsu & Lin (2002) [21]. Danh sách đầy đủ ở `README.md` gốc.

**Cấu hình SVM: phần nào giữ mặc định, phần nào chỉnh**

Mô hình là SVM tuyến tính chuẩn của scikit-learn: các tham số thuộc **cấu trúc** mô hình giữ mặc định, còn các tham số
**ảnh hưởng nhiều đến kết quả** đều được chỉnh. Cùng một cấu hình cho cả 3 notebook SVM.

Giữ mặc định:

| Tham số | Giá trị mặc định | Ý nghĩa |
|---|---|---|
| `StandardScaler()` | mean 0, std 1 | Chuẩn hoá đặc trưng (tính trên train) |
| `penalty` | `"l2"` | Phạt ½‖w‖², SVM chuẩn |
| `multi_class` | `"ovr"` | One-vs-rest, 4 siêu phẳng |
| `fit_intercept`, `intercept_scaling` | `True`, 1 | Có hệ số b |
| `tol` | 1e-4 | Ngưỡng dừng của bộ giải |
| `loss` | `"squared_hinge"` | max(0, 1 − y·f(x))², L2-SVM |
| `dual` | `"auto"` | Số ảnh train < số chiều → giải dạng đối ngẫu, ngược lại dạng gốc (primal); chỉ đổi tốc độ, không đổi mô hình |
| GridSearchCV `refit` | `True` | Sau khi chọn C, fit lại trên toàn bộ train |

Chỉnh khác mặc định:

| Tham số | Mặc định | Nhóm dùng | Mức ảnh hưởng |
|---|---|---|---|
| `C` | 1.0 | **Dò** trong {0.0001, 0.001, 0.01, 0.1, 1} | **Lớn nhất**: quyết định độ rộng margin và mức overfit |
| `class_weight` | `None` | `"balanced"` | Lớn: không có thì lớp ít ảnh bị bỏ qua |
| GridSearchCV `scoring` | accuracy | `"f1_macro"` | Vừa: quyết định C nào được chọn |
| GridSearchCV `cv` | 5 fold thường | 5 fold **theo nhóm** (`PredefinedSplit`) | Vừa: ảnh gần trùng không vừa ở fold train vừa ở fold chấm |
| `max_iter` | 1000 | 10⁶ | Chỉ để bộ giải kịp hội tụ, không đổi mô hình |
| `random_state`, `n_jobs` | `None` | 42, -1 | Chạy lại ra cùng kết quả; nhanh hơn |

`svm_hog_color` có thêm bước **`BlockWeights`** (nhóm tự viết, scikit-learn không có) để 2 khối đặc trưng đóng góp
ngang nhau.

**Đoạn mô tả dùng cho báo cáo:**

> SVM tuyến tính (soft-margin, squared hinge loss, chuẩn L2, one-vs-rest), cài đặt bằng `LinearSVC` của scikit-learn.
> Tham số `C` được chọn bằng tìm kiếm lưới với 5-fold cross-validation theo nhóm trên tập train, tiêu chí macro-F1.
> Dùng trọng số lớp cân bằng (`class_weight="balanced"`). Đặc trưng được chuẩn hoá bằng `StandardScaler`.
> Các tham số còn lại giữ mặc định của thư viện.

Không nên viết chung chung là "dùng mặc định": `C` và `class_weight` là 2 lựa chọn chính của mô hình và cả 2 đều khác
mặc định. `loss` và `dual` giữ mặc định của scikit-learn.

**Chọn `C` bằng `GridSearchCV`:**

| Tham số | Giá trị | Ý nghĩa | Nếu đổi |
|---|---|---|---|
| `PARAM_GRID` | `C ∈ {0.0001, 0.001, 0.01, 0.1, 1}` | C nhỏ: margin rộng, chấp nhận nhiều điểm sai (mô hình "mềm", ít overfit). C lớn: cố phân đúng mọi ảnh train (dễ overfit) | Thêm C ≥ 10: hội tụ rất chậm, thường không tốt hơn. Nếu `best_at_edge = True` thì nên mở rộng lưới về phía mép đó |
| `MAX_ITER` | 1e6 (truyền vào `LinearSVC` dạng `int(MAX_ITER)`) | Số vòng lặp tối đa của liblinear | Chạm ngưỡng → `converged = False`, nghiệm có thể chưa tối ưu; tăng lên hoặc giảm C |
| `N_JOBS` | -1 | Dùng mọi lõi CPU | |
| `SEED` | 42 | Cố định ngẫu nhiên | |

- Mỗi giá trị C được thử trên 5 fold theo nhóm có sẵn trong manifest (`PredefinedSplit`), chấm theo **macro-F1**.
  C có điểm trung bình cao nhất được chọn, rồi mô hình được huấn luyện lại trên **toàn bộ train**.
- Số lần chạy: (2 cách chia) × (2 chế độ mask) = 4 lần ở mỗi notebook SVM (HOG chỉ chạy ảnh xám).
  Mỗi lần fit 5 C × 5 fold + 1 lần fit cuối.
- Tên cấu hình (cả 3 notebook SVM): `linear_<mask|nomask>` (vd. `linear_mask`).

**Dòng log mỗi lần chạy**, vd.
`mixed linear_mask CV 0.812 | val 0.805 | test 0.798 | C = 0.01 | iter 63 | fit 12s (refit 0.4s) | đoán 0.15 ms/ảnh`:
macro-F1 CV trên train, trên val và trên test; C được chọn; số vòng lặp; thời gian GridSearchCV (và riêng refit);
thời gian dự đoán 1 ảnh. CV cao hơn hẳn val / test là dấu hiệu
overfit hoặc val / test khác phân bố.

### 4.5. Kết quả

`results.csv` có các cột chung (2.5, 2.6) cộng thêm:

| Cột | Ý nghĩa |
|---|---|
| `kernel`, `use_mask`, `n_features` | Cấu hình |
| `best_params` | C được chọn (JSON) |
| `cv_f1`, `cv_f1_std` | macro-F1 trung bình và độ lệch giữa 5 fold |
| `n_iter`, `converged` | Số vòng lặp; có hội tụ trước `MAX_ITER` không |
| `best_at_edge` | C tốt nhất nằm ở mép lưới (nên mở rộng lưới) |
| `solver` | Cách giải `dual="auto"` chọn cho lần refit: `primal` hoặc `dual` |
| `fit_seconds` | Thời gian chọn C + huấn luyện (GridSearchCV số C × 5 fold, cộng refit) |
| `refit_seconds` | Riêng lần huấn luyện lại trên toàn bộ train với C tốt nhất |
| `extract_ms_per_image` | Đọc + resize + trích đặc trưng 1 ảnh trên 1 lõi (ms) |
| `predict_ms_per_image` | Dự đoán cả loạt mọi ảnh, chia đều cho mỗi ảnh (ms) |
| `predict_single_ms` | Dự đoán từng ảnh một (batch = 1, như web demo), trung bình `N_LATENCY` ảnh (ms) |

**Đo thời gian để tìm chỗ nghẽn** (mọi phép đo dùng `time.perf_counter()`):

- Bước trích đặc trưng in bảng `ms_per_image`, `ms_p95`, `percent` cho từng công đoạn: `read` (đọc file + giải mã),
  `resize`, rồi từng khối đặc trưng × chế độ mask. Thời gian đo bên trong worker, nên không gồm thời gian chờ, chia việc
  hay thanh tiến trình. Dòng cuối so thời gian thực với tổng thời gian xử lý thuần: "song song hiệu quả" thấp hơn nhiều
  số lõi nghĩa là nghẽn ở đọc đĩa hoặc chi phí chia việc, không phải ở tính toán.
- Sau vòng huấn luyện, bảng (C × lần chạy) cho thời gian 1 lần fit (giây / fold) của từng C, lưu `cv_times.csv`.
  Khi bộ giải là dạng đối ngẫu (cột `solver` = `dual`), C lớn cần nhiều vòng lặp hơn hẳn nên thường chiếm phần lớn
  thời gian GridSearchCV.

Các bảng trong notebook:

- **Bảng mean ± std** trên test (mixed) và external: so các cấu hình (đọc theo 2.6).
- **Bảng có mask / không mask**: đọc theo 2.7.
- **Cấu hình tốt nhất theo val** (mục 7): ma trận nhầm lẫn, F1 từng lớp, cặp nhầm nhiều nhất. Chọn theo val, không theo
  test, để con số test không bị "chọn lọc".
- **Ảnh bị nhầm** (mục 8): đổi `TRUE`, `PRED` để xem cặp khác. Nên xem để hiểu vì sao nhầm (ảnh tối, nhãn gốc đáng
  ngờ, quả ở giữa 2 mức chín, ...).

Hình lưu ở `OUTPUT_DIR`: `confusion_best.png`, `hog_examples.png` (notebook có HOG).

---

## 5. `resnet18.ipynb`

**Mục đích:** mô hình học sâu để so với các mô hình đặc trưng thủ công. Mạng **tự học đặc trưng** từ ảnh, thay vì
dùng đặc trưng do người thiết kế (màu, HOG). Cần GPU và Internet (tải trọng số ImageNet).

### 5.1. Cách làm và vì sao

| Thành phần | Chọn gì | Vì sao |
|---|---|---|
| Mạng | ResNet18 tiền huấn luyện ImageNet, thay lớp cuối 1000 → 4 lớp | Nhỏ nhất trong họ ResNet, đủ cho vài nghìn ảnh, train nhanh trên GPU Kaggle. Trọng số ImageNet đã biết nhận cạnh, màu, kết cấu, nên cần ít ảnh hơn train từ đầu |
| Fine-tune | Huấn luyện tiếp **toàn bộ** mạng với LR nhỏ `1e-4` | LR nhỏ để không phá các trọng số đã học tốt |
| Ảnh vào | 2 chế độ: **không mask** (ảnh đầy đủ 224 × 224) và **có mask** (nền ngoài mask Otsu tô đen, trước khi tăng cường) | Không mask: mạng tự quyết định nhìn vào đâu, Grad-CAM kiểm tra sau. Có mask: mạng buộc phải dựa vào vỏ chuối. So 2 chế độ để biết tách nền có giúp không (2.7) |
| Chuẩn hoá | mean / std của ImageNet | Mạng đã học trên ảnh chuẩn hoá theo đúng các số này |
| Tăng cường (chỉ train) | Cắt ngẫu nhiên 80–100 % diện tích, lật ngang, lật dọc | Tạo thêm biến thể vị trí / hướng, giảm overfit. **Không đổi màu** (ColorJitter), vì màu vỏ chính là thông tin độ chín |
| Hàm mất mát | CrossEntropy có trọng số lớp = n / (4 × số ảnh lớp) | Giống `class_weight="balanced"` của SVM |
| Tối ưu | AdamW (weight decay `1e-4`) + learning rate giảm dạng cosine | Cấu hình phổ biến, ổn định khi fine-tune |
| Chọn epoch | Sau mỗi epoch tính macro-F1 **val**, giữ trọng số epoch tốt nhất | Tránh dùng epoch cuối khi đã bắt đầu overfit; không nhìn test |
| Seed | 3 seed (42, 43, 44) | Mạng có ngẫu nhiên. Báo **mean ± std giữa seed** cho biết kết quả có ổn định không |

### 5.2. Tham số

| Tham số | Giá trị | Nếu đổi |
|---|---|---|
| `USE_MASK` | `[True, False]` | Chỉ giữ 1 chế độ khi đã biết chế độ nào tốt hơn, thời gian giảm một nửa. Grad-CAM cần có `False` |
| `SEEDS` | `[42, 43, 44]` | Ít seed hơn thì nhanh hơn nhưng std giữa seed kém tin cậy |
| `EPOCHS` | 10 | Đường học (loss train, F1 val) còn tăng ở epoch cuối thì tăng lên (vd. 15) |
| `BATCH_SIZE` | 64 | Hết bộ nhớ GPU thì giảm (32) |
| `LR` | `1e-4` | Lớn hơn (`3e-4`) học nhanh hơn nhưng dễ dao động; quá lớn sẽ phá trọng số ImageNet |
| `WEIGHT_DECAY` | `1e-4` | Tăng nếu overfit (loss train giảm mà F1 val giảm) |
| `NUM_WORKERS` | 2 | Số tiến trình đọc ảnh song song (Kaggle có 4 CPU). Tăng nếu `data_wait_percent` cao |
| `N_TIMING` | 200 | Số ảnh dùng để đo ms / ảnh (chuẩn bị ảnh, dự đoán từng ảnh một) |

Thời gian: 2 chế độ mask × 2 cách chia × 3 seed = **12 lần train** × 10 epoch, mỗi lần vài phút trên GPU Kaggle.
Cùng seed thì hai chế độ có cùng khởi tạo lớp cuối và cùng thứ tự batch, chỉ khác ảnh đầu vào.

### 5.3. Đọc kết quả

- **Đường học** (`learning_curves.png`): loss train giảm đều; F1 val tăng rồi đi ngang. F1 val giảm trong khi loss vẫn
  giảm là overfit. Lúc đó trọng số epoch tốt nhất (`best_epoch`) đã được giữ lại.
- **Ảnh mẫu 2 chế độ** (`mask_examples.png`): hàng trên ảnh đầy đủ, hàng dưới ảnh đã tô nền. Kiểm tra mask cắt đúng quả.
- **Bảng từng (chế độ mask, seed)** (± std bootstrap) và **bảng trung bình ± std giữa seed** theo chế độ mask. Nên ghi
  bảng thứ hai lên slide.
- **Bảng có mask / không mask** (`mask_compare.csv`): macro-F1 trung bình 3 seed của 2 chế độ trên test và external,
  cột `delta = mask − nomask`. `|delta|` nhỏ hơn std giữa seed thì nói "tương đương".
- **Cấu hình tốt nhất theo val** (chế độ mask + seed): ma trận nhầm lẫn, F1 từng lớp.
- **Grad-CAM** (Selvaraju et al., 2017): tô vùng ảnh mà mạng dựa vào để chọn lớp. Lấy bản đồ đặc trưng 7 × 7 của
  `layer4`, đánh trọng số từng kênh theo gradient của điểm lớp dự đoán, cộng lại, bỏ phần âm, phóng về 224 × 224.
  Vùng đỏ nên nằm **trên quả chuối**. Chỉ chạy trên mô hình **không mask** (seed tốt nhất theo val trong các mô hình
  không mask), vì mô hình có mask không thấy nền nên câu hỏi "có nhìn vào nền không" không còn ý nghĩa.
- **Kiểm tra Grad-CAM bằng số:** `cam_trong_mask` (tỉ lệ Grad-CAM nằm trong mask) so với `dien_tich_mask` (tỉ lệ ảnh là
  chuối). Ví dụ chuối chiếm 30 % ảnh mà 80 % Grad-CAM nằm trên chuối thì mạng nhìn đúng chỗ. Nếu hai số xấp xỉ nhau thì
  mạng nhìn cả nền, có thể đang "học tắt" theo dataset; khi đó điểm external thường thấp.

**Đo tốc độ** (mọi phép đo dùng `time.perf_counter()`):

| Ở đâu | Đo gì | Đọc thế nào |
|---|---|---|
| Mục 4, *Tốc độ chuẩn bị ảnh* | ms / ảnh của `read` (đọc + giải mã), `mask` (đọc mask + tô nền), `transform` (tăng cường + chuẩn hoá), 1 tiến trình, `N_TIMING` ảnh | `NUM_WORKERS × 1000 / tổng ms` = số ảnh / giây DataLoader chuẩn bị được tối đa |
| Log mỗi epoch, `history.csv` | `train_seconds`, `val_seconds`, `images_per_second`, `data_wait_percent` (% thời gian GPU đứng chờ DataLoader) | Chờ dữ liệu cao (vd. > 30 %) → nghẽn ở đọc ảnh, tăng `NUM_WORKERS`; thấp → GPU là giới hạn. Epoch 1 cao hơn vì khởi động tiến trình đọc |
| `results.csv` | `train_seconds` (cả lần train), `images_per_second` (trung vị các epoch), `data_wait_percent` (trung bình, bỏ epoch 1), `predict_ms_per_image` (dự đoán cả loạt, gồm đọc ảnh), `predict_single_ms` (mô hình dự đoán 1 ảnh, batch = 1, không gồm đọc ảnh) | So tốc độ với 3 notebook SVM (`extract_ms_per_image`, `predict_single_ms`) |

Output: `results.csv` (`config = <mask|nomask>_seed<n>`, thêm cột `use_mask`, `seed`, `best_epoch` và các cột tốc độ), `history.csv`,
`learning_curves.png`, `mask_examples.png`, `mask_compare.csv`, `confusion_best.png`, `gradcam.png`,
`resnet18_<mask|nomask>_<cách chia>_seed<n>.pt` (trọng số).

---

## 6. `compare.ipynb`

**Mục đích:** gộp `results.csv` của 4 mô hình thành bảng và hình cho slide / báo cáo. Không huấn luyện gì.

1. **Tham số:** `RESULT_FILES` là đường dẫn `results.csv` của từng mô hình. Mô hình chưa chạy thì để trống.
2. **Chọn 1 cấu hình mỗi mô hình** theo macro-F1 **val** (mixed). Mỗi mô hình có nhiều cấu hình (mask, seed);
   nếu chọn theo test thì sẽ thiên vị mô hình có nhiều cấu hình hơn.
3. **Bảng chính:** mean ± std bootstrap trên test (mixed) và external. Lưu `table_test.csv`, `table_external.csv`.
4. **Biểu đồ cột** macro-F1 test vs external (`compare.png`): khoảng chênh 2 cột cho biết mô hình giảm bao nhiêu khi gặp
   dataset lạ.
5. **Ma trận nhầm lẫn** và **F1 từng lớp** trên test của mỗi mô hình.
6. **Bảng có mask / không mask** cho cả 4 mô hình (`mask_compare.csv`, `mask_compare_table.csv`): với mỗi
   (mô hình, use_mask), chọn cấu hình tốt nhất theo val (ResNet18: seed tốt nhất) rồi lấy macro-F1 test và external;
   cột `delta = mask − nomask`. `results.csv` của ResNet18 bản cũ (chưa có cột `use_mask`) bị bỏ qua ở bảng này.

**Cách viết kết luận cho đúng:**

- So mô hình bằng **macro-F1 test ± std**; chênh lệch nhỏ hơn khoảng 1 std thì nói "tương đương".
- Nói về khả năng **tổng quát hoá** bằng **external**.
- So `svm_color` / `svm_hog` / `svm_hog_color` để nói **mỗi loại đặc trưng đóng góp bao nhiêu**.
- So SVM tốt nhất với ResNet18 để nói **đặc trưng thủ công vs học sâu**, kèm Grad-CAM.

---

## 7. Muốn thay đổi thì phải chạy lại gì

| Thay đổi | Ở đâu | Phải chạy lại |
|---|---|---|
| Ngưỡng trùng / nhóm, tỉ lệ chia, kích thước ảnh, mask, seed chia tập | `preprocessing` | `preprocessing` → tạo phiên bản Dataset mới → **cả 4 mô hình** → `compare` |
| Đặc trưng (bins, tham số HOG, thống kê) | Notebook SVM đó | Notebook đó → `compare` |
| Lưới C, `MAX_ITER` | Notebook SVM đó | Notebook đó → `compare` |
| Epoch, LR, seed, tăng cường | `resnet18` | `resnet18` → `compare` |
| Chỉ dùng có mask (hoặc không mask) | `USE_MASK` ở mục *Tham số* của **cả 4 notebook mô hình** | Cả 4 → `compare` (không cần chạy lại `preprocessing`) |
| Hàm dùng chung (độ đo, định dạng `results.csv`) | **Cả 4 notebook mô hình** (+ `compare` nếu sửa `summary_table` / `plot_confusion`) | Cả 4 → `compare` |

Sau khi chạy lại `preprocessing`, kiểm tra lại các bảng ở 3.4 **trước** khi chạy mô hình.

---

## 8. Câu hỏi thường gặp

**Vì sao không dùng test để chọn cấu hình, dù chỉ "xem thử"?**
Mỗi lần nhìn test rồi sửa là một lần "học" theo test. Con số test cuối sẽ cao hơn thực tế. Val sinh ra để chọn,
test chỉ để báo cáo.

**Vì sao đã có 5 fold CV rồi vẫn cần val?**
CV trên train dùng để chọn `C` bên trong mỗi lần chạy. Val dùng để chọn giữa các **cấu hình** khác nhau (có / không mask),
và để chọn epoch / seed cho ResNet, vốn không chạy CV vì quá tốn thời gian.

**Vì sao dùng macro-F1 làm độ đo chính, không phải accuracy?**
Các lớp không đều nhau. Accuracy có thể cao dù mô hình đoán sai gần hết một lớp nhỏ. Macro-F1 tính mỗi lớp nặng như nhau.

**Điểm external thấp hơn test nhiều, mô hình có hỏng không?**
Không. Đó là điều cần đo. BananaImageBD chụp bằng điện thoại, khác nền, khác giống chuối. Khoảng chênh cho biết mô hình
phụ thuộc vào "kiểu ảnh" của dataset train đến đâu. Mô hình có khoảng chênh nhỏ hơn là mô hình tổng quát hoá tốt hơn.

**Std bootstrap rất nhỏ, vậy kết quả chắc chắn đúng?**
Std bootstrap chỉ đo dao động do tập test hữu hạn. Nó không đo lỗi do ánh xạ nhãn xấp xỉ, do mask, hay do chọn seed
chia tập. Đổi `SEED` của `preprocessing` có thể làm điểm thay đổi nhiều hơn std bootstrap.

**`best_at_edge = True` hoặc `converged = False` thì làm gì?**
`best_at_edge`: C tốt nhất nằm ở mép lưới, nên thêm giá trị nhỏ hơn (nếu chọn 0.0001) hoặc lớn hơn (nếu chọn 1).
`converged = False`: tăng `MAX_ITER`. Với C lớn, đó thường là dấu hiệu C quá lớn.

**Vì sao `svm_hog` điểm thấp?**
HOG mô tả cạnh, gần như không có màu. Mà màu là dấu hiệu độ chín rõ nhất. `svm_hog` có mặt để đo đúng điều này:
hình dạng / kết cấu **một mình** được bao nhiêu, và ghép thêm có giúp màu không (`svm_hog_color`).

---

## 9. Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Rò rỉ dữ liệu (leakage) | Thông tin của tập đánh giá lọt vào lúc train, làm điểm cao giả tạo |
| Phân tầng (stratify) | Chia sao cho tỉ lệ từng nhóm (nhãn × dataset) ở mọi tập gần như nhau |
| Fold, CV | Chia train thành 5 phần; lần lượt dùng 1 phần để chấm, 4 phần để học; lấy trung bình 5 lần |
| Kiểm định ngoài (external) | Đánh giá trên dataset mô hình không hề thấy khi train |
| Bootstrap | Lấy mẫu lại có hoàn lại để ước lượng độ dao động của một con số |
| Macro | Trung bình đều các lớp |
| pHash, dHash, aHash | Hash cảm nhận: mã ngắn tóm tắt bố cục sáng tối của ảnh; ảnh giống nhau có mã gần nhau. pHash dùng DCT (đang dùng), dHash so pixel kề nhau, aHash so với độ sáng trung bình |
| Khoảng cách Hamming | Số bit khác nhau giữa 2 mã |
| Otsu | Thuật toán tự chọn ngưỡng tách histogram thành 2 nhóm, sao cho phương sai giữa 2 nhóm lớn nhất (Otsu, 1979) |
| HSV | Không gian màu: H (sắc độ), S (độ bão hoà), V (độ sáng) |
| HOG | Histogram of Oriented Gradients: đặc trưng mô tả hướng cạnh theo từng ô |
| Siêu phẳng, margin | Mặt phân cách tuyến tính giữa các lớp; margin là khoảng cách từ mặt đó tới các điểm gần nhất |
| C (SVM) | Mức phạt điểm nằm sai phía: lớn → cố khớp train, nhỏ → margin rộng |
| Fine-tune | Huấn luyện tiếp một mạng đã học sẵn trên dữ liệu mới |
| Grad-CAM | Bản đồ vùng ảnh mà CNN dựa vào để ra quyết định |
| Seed | Số khởi tạo bộ sinh ngẫu nhiên; cùng seed thì chạy lại ra cùng kết quả |

---

## 10. Bảng tổng hợp tham số và lý do chọn

Mọi tham số chính nằm ở mục *Tham số* (biến viết hoa) đầu mỗi notebook. Cột **Mặc định** là giá trị mặc định của
thư viện (scikit-learn 1.9, scikit-image 0.26, PyTorch / torchvision); "—" là tham số do nhóm đặt, thư viện không có
mặc định. Cột **Loại** dùng khi viết báo cáo:

- **Chuẩn**: theo bài báo gốc hoặc quy ước chung, không cần dò.
- **Dò**: chọn bằng dữ liệu (CV trên train hoặc val), không nhìn test.
- **Tự chọn**: đặt theo kinh nghiệm / chi phí tính toán, **chưa dò kỹ**. Nên ghi là "chưa tối ưu" trong báo cáo; nếu
  có thời gian, ưu tiên dò `PIXELS_PER_CELL`, `HSV_BINS`, `LR`.

### 10.1. Kích thước ảnh: preprocessing lưu 224 × 224, SVM thu về 128 × 128, ResNet giữ 224 × 224

`preprocessing` lưu **một bộ** ảnh 224 × 224 + mask cho cả 4 mô hình. Không notebook nào đọc lại ảnh gốc, nên đổi
mô hình hay chế độ mask không cần chạy lại preprocessing. Mỗi phương pháp tự đưa ảnh về kích thước của nó khi đọc:

| Notebook | Ảnh đưa vào đặc trưng / mạng | Ghi chú |
|---|---|---|
| `svm_color` | 224 → **128 × 128** (HSV) | Histogram chia cho tổng số pixel nên gần như không đổi khi thu nhỏ |
| `svm_hog` | 224 → **128 × 128** xám | HOG cần mọi ảnh cùng kích thước để có 1764 chiều |
| `svm_hog_color` | 224 → **128 × 128** (HOG xám, HSV) | |
| `resnet18` | 224 × 224 RGB | Kích thước ResNet18 được huấn luyện trên ImageNet |

3 notebook SVM thu về 128 × 128 bằng `read_small` (`SVM_SIZE`): ảnh `INTER_AREA`, mask `INTER_NEAREST` (vẫn chỉ 0 / 1).
Mọi khối đặc trưng SVM vì vậy tính trên **cùng một ảnh**, các SVM so với nhau công bằng.

Vì sao preprocessing lưu 224: (1) đúng kích thước vào của ResNet18 / ImageNet; (2) mọi ảnh cùng tỉ lệ nên đặc trưng phụ thuộc
độ phân giải (độ lớn gradient, mật độ cạnh) so sánh được giữa các dataset, mô hình không học được "ảnh to = dataset X";
(3) lưu 1 bộ lớn nhất cần dùng; SVM thu nhỏ từ 224 xuống 128 nhanh và không cần chạy lại preprocessing.
Pad vuông bằng lặp pixel biên trước khi resize nên quả không bị méo.

### 10.2. `preprocessing`

| Tham số | Giá trị | Mặc định | Loại | Lý do |
|---|---|---|---|---|
| `IMAGE_SIZE` | 224 | — | Chuẩn | Kích thước vào của ResNet18 (ImageNet); xem 10.1 |
| Resize | `INTER_AREA` sau khi pad vuông (`BORDER_REPLICATE`) | — | Chuẩn | `INTER_AREA` là cách thu nhỏ ít răng cưa nhất của OpenCV; pad lặp biên không tạo cạnh giả, không méo quả |
| Hàm hash | pHash 256 bit | — | Dò | Tách bản sao / ảnh khác tốt nhất trong 6 hash đã so (`eda.ipynb` mục 10; 3.2 bước 2) |
| `DUP_THR` | 10 bit (/ 256) | — | Dò | pHash khác ≤ 10 bit và cùng nhãn → bản sao; chọn theo phân bố khoảng cách ở `eda.ipynb` mục 10 |
| `GROUP_THR` | 24 bit (/ 256) | — | Dò | Rộng hơn `DUP_THR` để gom cả ảnh chụp lại cùng quả vào 1 nhóm (cùng 1 tập), vẫn cách xa vùng ảnh khác nhau (≥ ~15 %); `check_no_leakage` và `threshold_sweep.csv` kiểm tra lại |
| `SPLIT_RATIO` | 70 / 15 / 15 % | — | Chuẩn | Tỉ lệ phổ biến; val và test đủ lớn để std bootstrap nhỏ (xem 2.3) |
| `EXTERNAL_DATASET` | BananaImageBD | — | Tự chọn | Dataset khác nhất (chụp điện thoại, nền khác) → kiểm tra tổng quát hoá |
| CV trên train | 5 fold theo nhóm (`StratifiedGroupKFold`) | `n_splits=5` | Chuẩn | 5 fold là mặc định của scikit-learn; theo nhóm để không rò rỉ |
| `SEED` | 42 | — | Tự chọn | Cố định để chạy lại ra cùng cách chia |
| Mask: làm mờ | Gauss 5 × 5 | — | Tự chọn | Bớt nhiễu trước Otsu; 5 × 5 nhỏ so với ảnh 224 |
| Mask: ngưỡng | Otsu trên kênh S | Otsu không có tham số | Chuẩn | Otsu (1979); kênh S tách nền trắng / xám với vỏ chuối tốt hơn ảnh xám (3.2) |
| Mask: hình thái học | Mở rồi đóng, nhân elip 5 × 5 | — | Tự chọn | Xoá đốm nhiễu nền, lấp khe nhỏ trên vỏ |
| Mask: thành phần liên thông | Giữ vùng ≥ 10 % vùng lớn nhất | — | Tự chọn | Bỏ mảnh vụn, vẫn giữ được nhiều quả trong 1 ảnh |
| Mask: diện tích hợp lệ | 2–95 % ảnh | — | Tự chọn | Ngoài khoảng này coi là Otsu thất bại, dùng cả ảnh (`mask_failed`) |

### 10.3. Ba notebook SVM

**Dùng chung cho cả 3 notebook:**

| Tham số | Giá trị | Mặc định | Loại | Lý do |
|---|---|---|---|---|
| `USE_MASK` | `[True, False]` | — | Dò | Train cả 2 chế độ để đo tác dụng của tách nền (2.7) |
| `SVM_SIZE` | 128 × 128 (ảnh `INTER_AREA`, mask `INTER_NEAREST`) | — | Tự chọn | Mọi đặc trưng SVM dùng chung 1 kích thước; HOG cần kích thước cố định; 128 đủ thấy đốm, vết nhăn mà vẫn nhanh (10.1) |
| `SCHEMES` | `mixed`, `external` | — | Chuẩn | Test cùng miền và kiểm định ngoài (2.4) |
| Chuẩn hoá đặc trưng | `StandardScaler()` | mặc định | Chuẩn | SVM nhạy với thang đo; đưa mỗi chiều về mean 0, std 1 |
| Bộ phân loại | `LinearSVC` (liblinear) | — | Chuẩn | SVM tuyến tính, nhanh hơn `SVC(kernel="linear")` nhiều lần (4.4) |
| `loss` | `squared_hinge` | `squared_hinge` | Chuẩn | Theo mặc định của scikit-learn |
| `dual` | `"auto"` | `"auto"` | Chuẩn | Theo mặc định của scikit-learn: tự chọn primal / dual theo số ảnh và số chiều |
| `C` | Dò trong `PARAM_GRID` = {0.0001, 0.001, 0.01, 0.1, 1} | 1.0 | Dò | Không biết trước; lưới log 10. Không có C ≥ 10 vì hội tụ rất chậm và thường không tốt hơn |
| `class_weight` | `"balanced"` | `None` | Chuẩn | Các lớp không đều; lớp ít ảnh bị phạt nặng hơn khi sai |
| `multi_class` | `"ovr"` | `"ovr"` | Chuẩn | Mặc định; 4 lớp → 4 siêu phẳng (4.4) |
| `MAX_ITER` | 1e6 | 1000 | Tự chọn | Đặt rất lớn để bộ giải chạy đến khi hội tụ theo `tol`; cột `converged` báo nếu vẫn chưa đủ |
| GridSearchCV `cv` | 5 fold theo nhóm có sẵn trong manifest (`PredefinedSplit`) | 5 fold không theo nhóm | Chuẩn | Fold theo nhóm để ảnh gần trùng không vừa ở fold train vừa ở fold chấm |
| GridSearchCV `scoring` | macro-F1 | accuracy | Chuẩn | Các lớp lệch nhau; macro-F1 tính mỗi lớp nặng như nhau (2.5) |
| `N_JOBS` | -1 | `None` (1 lõi) | — | Dùng mọi lõi CPU, chỉ ảnh hưởng tốc độ |
| `SEED` | 42 | — | Tự chọn | Chạy lại ra cùng kết quả |
| Bootstrap | 1000 lần | — | Chuẩn | Đủ để std ổn định (Efron & Tibshirani, 1993) |

**Riêng từng notebook:**

| Tham số | Giá trị | Mặc định | Loại | Notebook | Lý do |
|---|---|---|---|---|---|
| `HSV_BINS` | 12 → 12³ = 1728 chiều | — | Tự chọn | `svm_color`, `svm_hog_color` | 8 (512 chiều) thô; 16 (4096 chiều) thưa, cần nhiều ảnh hơn. 12 ở giữa |
| HSV | `COLOR_RGB2HSV_FULL`, 3 kênh thang 0..255 | — | Chuẩn | như trên | H đủ 256 mức thay vì 0..179 của `COLOR_RGB2HSV` |
| `ORIENTATIONS` | 9 (0–180°) | 9 | Chuẩn | `svm_hog`, `svm_hog_color` | Giá trị của Dalal & Triggs (2005) |
| `PIXELS_PER_CELL` | 16 × 16 | 8 × 8 | Tự chọn | như trên | Với ảnh 128, cell 8 cho ~8100 chiều, quá nhiều so với vài nghìn ảnh; cell 16 cho 1764 chiều |
| `CELLS_PER_BLOCK` | 2 × 2 | 3 × 3 | Chuẩn | như trên | Cấu hình tốt nhất trong Dalal & Triggs (2005) |
| `block_norm` | L2-Hys | L2-Hys | Chuẩn | như trên | Như bài báo gốc |
| Nền khi có mask (HOG) | tô trắng | — | Tự chọn | như trên | Nền trắng đồng nhất → HOG không bắt cạnh vật thể ở nền |
| `BlockWeights` | nhân khối b với √(D / (k · d_b)) | — | Tự chọn | `svm_hog_color` | 2 khối đặc trưng đóng góp ngang nhau, khối ít chiều không bị lấn át (4.4) |

### 10.4. `resnet18`

| Tham số | Giá trị | Mặc định | Loại | Lý do |
|---|---|---|---|---|
| Mạng | ResNet18, trọng số `IMAGENET1K_V1` | — | Chuẩn | Nhỏ nhất họ ResNet, đủ cho vài nghìn ảnh, train nhanh trên GPU Kaggle; học chuyển giao cần ít ảnh hơn train từ đầu |
| Lớp cuối | `Linear(512, 4)` | 1000 lớp | Chuẩn | 4 lớp độ chín |
| Fine-tune | Toàn bộ mạng | — | Chuẩn | Ảnh chuối khác ImageNet nên cho cả mạng thích nghi, với LR nhỏ |
| `USE_MASK` | `[True, False]` | — | Dò | Như SVM; có mask = nền tô đen trước khi tăng cường |
| Chuẩn hoá | mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` | — | Chuẩn | Bắt buộc: mạng đã học trên ảnh chuẩn hoá theo đúng các số này |
| Tăng cường | `RandomResizedCrop(224, scale=(0.8, 1.0))`, lật ngang, lật dọc | `scale=(0.08, 1.0)` | Tự chọn | Cắt tối thiểu 80 % để không mất quả; mặc định 8 % quá mạnh với ảnh 1 quả. **Không** `ColorJitter` vì màu là thông tin độ chín |
| Hàm mất mát | `CrossEntropyLoss`, trọng số lớp n / (4 × số ảnh lớp) | không trọng số | Chuẩn | Giống `class_weight="balanced"` của SVM |
| Tối ưu | `AdamW` | — | Chuẩn | Cấu hình phổ biến, ổn định khi fine-tune |
| `LR` | 1e-4 | 1e-3 | Tự chọn | Fine-tune cần LR nhỏ để không phá trọng số ImageNet |
| `WEIGHT_DECAY` | 1e-4 | 1e-2 | Tự chọn | Phạt nhẹ, vì đã có tăng cường và chọn epoch theo val |
| Lịch LR | `CosineAnnealingLR(T_max=EPOCHS)` | — | Chuẩn | LR giảm mượt về 0 ở epoch cuối |
| `EPOCHS` | 10 | — | Tự chọn | Đủ ngắn để chạy 12 lần trên GPU Kaggle; epoch val tốt nhất được giữ lại. Nếu đường học F1 val còn tăng ở epoch cuối thì tăng lên |
| Chọn epoch | macro-F1 **val** cao nhất | — | Dò | Không dùng epoch cuối nếu đã overfit; không nhìn test |
| `BATCH_SIZE` | 64 | 1 | Tự chọn | Vừa bộ nhớ GPU T4 / P100 với ảnh 224 |
| `SEEDS` | 42, 43, 44 | — | Chuẩn | Mạng có ngẫu nhiên; 3 seed để báo mean ± std giữa seed |
| `NUM_WORKERS` | 2 | 0 | — | Đọc ảnh song song (Kaggle 4 CPU), chỉ ảnh hưởng tốc độ |
| Grad-CAM | `layer4` | — | Chuẩn | Lớp tích chập cuối (Selvaraju et al., 2017) |

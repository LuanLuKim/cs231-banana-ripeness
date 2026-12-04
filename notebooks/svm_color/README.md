# `svm_color.ipynb`: SVM trên đặc trưng màu RGB

Phân loại 4 mức độ chín (`Unripe`, `Half_Ripe`, `Ripe`, `Overripe`) chỉ dựa vào **màu vỏ chuối**.

```
ảnh 224×224 + mask Otsu ──► đặc trưng màu 66 chiều ──► StandardScaler ──► SVM (linear / RBF) ──► nhãn
```

## Chạy trên Kaggle

1. Đã chạy notebook `preprocessing` (output có `manifest.csv`, `images/`, `masks/`).
2. Tạo notebook mới, **File → Import Notebook** → chọn `svm_color.ipynb`.
3. **Settings → Internet = On** (cell đầu clone code `src/` từ GitHub, nhánh `main`). CPU là đủ, không cần GPU:
   SVM của scikit-learn chỉ chạy trên CPU.
4. **Add Input** = output của notebook `preprocessing`. Sửa `DATA_DIR` ở mục 1 thành thư mục chứa `manifest.csv`.
5. **Run All**. Thanh tiến trình (`tqdm`) hiện số phần trăm và thời gian còn lại của bước trích đặc trưng
   và từng cấu hình SVM. Xong thì **Save Version** để giữ `results.csv`.

## Notebook làm gì

| Mục | Nội dung | Code dùng |
|---|---|---|
| 1. Tham số | Đường dẫn, số bin, kernel, lưới tham số SVM | |
| 2. Đọc dữ liệu | Đọc `manifest.csv`, xem số ảnh mỗi tập | `src.preprocess.load_manifest` |
| 3. Đặc trưng màu | Mỗi ảnh tính 2 vector: chỉ pixel trong mask, và cả ảnh | `src.features.extract_rgb_features` |
| 4. Huấn luyện | 8 lần chạy = 2 cách chia × 2 kernel × 2 chế độ mask | `sklearn` `GridSearchCV`, `SVC` |
| 5. Kết quả | Bảng macro-F1 ± std cho test và external | `src.evaluate.summary_table` |
| 6. Cấu hình tốt nhất | Chọn theo **val**, vẽ ma trận nhầm lẫn, F1 từng lớp | `src.evaluate.plot_confusion` |
| 7. Ảnh bị nhầm | Xem ảnh test nhầm `Half_Ripe → Ripe` (đổi được) | |

### Đặc trưng màu (66 chiều)

Với mỗi kênh R, G, B, chỉ lấy pixel trong mask (nếu dùng mask):

- **Histogram 16 bin**, chuẩn hoá tổng = 1 → 3 × 16 = 48 chiều. Cho biết màu nào chiếm bao nhiêu phần vỏ.
- **6 thống kê của histogram** (Gonzalez & Woods): mean, std, skewness, energy, smoothness, entropy → 3 × 6 = 18 chiều.

Chuối xanh → vàng → nâu nên phân bố kênh R và G thay đổi rõ theo độ chín. Mask Otsu bỏ nền, để histogram
chỉ phản ánh vỏ chuối.

### Huấn luyện và chọn tham số

- `Pipeline(StandardScaler, SVC)`: chuẩn hoá chỉ học trên phần train của từng fold, không rò rỉ.
- `class_weight="balanced"`: bù cho số ảnh không đều giữa các lớp.
- `GridSearchCV(..., cv=PredefinedSplit(cv_fold))`: dùng **5 fold theo nhóm** đã chia sẵn trong manifest,
  nên ảnh gần trùng (và 4 góc chụp của cùng 1 quả trong BananaID) không bị tách sang 2 fold. Chấm theo macro-F1.
- Tốc độ: `n_jobs=N_JOBS` (mặc định -1 = mọi lõi CPU) chạy song song các lần fit; `SVC(cache_size=500)` cho libsvm
  giữ nhiều giá trị kernel hơn trong bộ nhớ. Thanh tiến trình đếm số lần fit đã xong (móc vào `joblib`,
  thư viện mà `GridSearchCV` dùng để chạy song song).
- Lưới tham số: linear `C ∈ {0.01, 0.1, 1, 10}`; RBF `C ∈ {0.1, 1, 10, 100}`, `gamma ∈ {scale, 0.01, 0.1}`.
- Điều kiện dừng: `SVC` giải bằng SMO (libsvm), không train theo epoch mà chạy đến khi hội tụ (`tol=1e-3`).
  Bài toán SVM lồi nên hội tụ là đạt nghiệm tối ưu duy nhất; độ phức tạp mô hình do `C` / `gamma` quyết định.
  `max_iter=MAX_ITER` (1 000 000) chỉ là ngưỡng an toàn chống chạy treo. Sau khi fit, số vòng SMO thực tế của
  mô hình tốt nhất (`n_iter`, lấy lớn nhất trong các bộ one-vs-one) được in ra và lưu vào `results.csv`;
  nếu chạm ngưỡng thì notebook in cảnh báo và cột `converged` = `False`.

Quy tắc dùng dữ liệu: **train** để chọn tham số → **val** để chọn cấu hình → **test / external** chỉ để báo cáo.

### Hai cách chia (`SCHEMES`)

- `mixed`: gộp 3 dataset rồi chia train / val / test → test **cùng miền** với train.
- `external`: train / val / test từ BananaID + BananaRipeness_GitHub; **BananaImageBD để riêng** làm tập kiểm định
  ngoài. Điểm external thấp hơn nhiều so với test cho thấy mô hình nhạy với thay đổi miền (máy chụp, nền, giống chuối).

## Kết quả lưu ở `/kaggle/working/svm_color/`

| File | Nội dung |
|---|---|
| `results.csv` | 1 dòng = (cấu hình, cách chia, tập đánh giá): accuracy, precision / recall / F1 macro, `*_std` (bootstrap 1000 lần), F1 từng lớp, ma trận nhầm lẫn `cm`, `best_params`, `cv_f1`, `n_iter`, `converged`. Notebook `compare` đọc file này. |
| `confusion_best.png` | Ma trận nhầm lẫn của cấu hình tốt nhất (test và external) |

Tên cấu hình: `<kernel>_<mask|nomask>`, vd. `rbf_mask`.

## Muốn thử thêm

Chỉ cần sửa mục 1: đổi `BINS` (8, 32), mở rộng `PARAM_GRID`, hoặc bỏ bớt lựa chọn luôn thua để chạy nhanh hơn.

## Công trình liên quan (cách làm tương tự)

Các bài báo về phân loại độ chín chuối có cách làm tương tự notebook này. Ghi lại để đối chiếu và trích dẫn trong báo cáo (phần *công trình liên quan*).

| Bài báo | Giống | Khác |
|---|---|---|
| Mendoza & Aguilera (2004) | Đặc trưng màu của vỏ (sau khi tách nền) + bộ phân loại thống kê | Dùng L\*a\*b\*, tỉ lệ đốm nâu, độ tương phản; 7 mức chín, 49 mẫu |
| Mazen & Nashat (2019) | Đặc trưng màu + thống kê kết cấu, 4 mức chín | Thêm đặc trưng đốm nâu và kết cấu Tamura; dùng mạng nơ-ron (ANN) |
| Zhu & Spachos (2021) | Đặc trưng màu + kết cấu, bộ phân loại **SVM** | Thêm tầng YOLOv3 tìm vùng vỏ hỏng; dữ liệu 150 ảnh tự chụp |
| Zhuang et al. (2019) | Đặc trưng màu, so sánh nhiều bộ phân loại trong đó có SVM | Kết hợp thêm HOG và kết cấu |

- Mendoza, F., & Aguilera, J. M. (2004). Application of image analysis for classification of ripening bananas. *Journal of Food Science*, 69(9), E471–E477.
- Mazen, F. M. A., & Nashat, A. A. (2019). Ripeness classification of bananas using an artificial neural network. *Arabian Journal for Science and Engineering*, 44(8), 6901–6910. doi:10.1007/s13369-018-03695-5
- Zhu, L., & Spachos, P. (2021). Support vector machine and YOLO for a mobile food grading system. *Internet of Things*, 100359. doi:10.1016/j.iot.2021.100359 (arXiv:2101.01418)
- Zhuang, J., Hou, C., Tang, Y., He, Y., Guo, Q., Miao, A., Zhong, Z., & Luo, S. (2019). Assessment of external properties for identifying banana fruit maturity stages using optical imaging techniques. *Sensors*, 19(13), 2910. doi:10.3390/s19132910
- Baglat, P., Hayat, A., Mendonça, F., Gupta, A., Mostafa, S. S., & Morgado-Dias, F. (2023). Non-destructive banana ripeness detection using shallow and deep learning: A systematic review. *Sensors*, 23(2), 738. doi:10.3390/s23020738

## Tham khảo

- scikit-learn: [`SVC`](https://scikit-learn.org/stable/modules/svm.html),
  [`GridSearchCV`](https://scikit-learn.org/stable/modules/grid_search.html),
  [`PredefinedSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.PredefinedSplit.html).
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). (thống kê của histogram)
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.

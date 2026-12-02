# HANDOFF — tiếp tục dự án CS231 (phân loại độ chín chuối)

> File này để Claude (bản desktop, có quyền vào thư mục máy) đọc và làm tiếp.
> Nhóm 3 người, mỗi người một phần mô hình. Trả lời bằng **tiếng Việt**.
> Thư mục làm việc trên máy: `D:\Luan\Study\CS231\DoAn\` (repo này nằm trong đó).
> GitHub: **https://github.com/LuanLuKim/cs231-banana-ripeness** (public). Teammate có quyền write.
> Commit đứng tên **LuanLuKim <kimluanlu95@gmail.com>**, không thêm co-author.
> **Phạm vi Claude:** chỉ viết code phần `color_svm` (histogram màu + SVM/KNN). Phần HOG do người phụ trách HOG tự làm
> (đã xong); ResNet18 vẫn là khung (`TODO(resnet18)`).
> **Notebook:** người dùng muốn TỰ sửa notebook. Claude chỉ hướng dẫn, không sửa / commit notebook khi chưa được nhờ.
>
> **Quan trọng:** máy và GitHub chỉ giữ CODE. Mọi lần chạy thật (preprocessing, train) đều chạy trên **Kaggle**:
> cell đầu notebook `!git clone` repo vào `/tmp/code` → `sys.path.insert(0, "/tmp/code")` → import và gọi.
> Đường dẫn dữ liệu người dùng tự điền vào dict `PATH` trong notebook; tham số nằm ở `configs/*.yaml`.
> Không tải dataset về máy, không chạy train trên máy. Trên máy chỉ chạy `pytest` (dữ liệu giả).

## 1. Bối cảnh

- Đề tài: ảnh 1 quả chuối → 1 trong 4 mức `Unripe, Half_Ripe, Ripe, Overripe`.
- 3 dataset trên Kaggle:
  - `anhnguyen7508/bananaid` (BananaID)
  - `anhnguyen7508/bananaimagebd` (BananaImageBD)
  - `kimlunl/bananaripeness-github` (BananaRipeness_GitHub)
- Phân công (mỗi người một notebook, cùng dùng output của preprocessing):
  - **color_svm**: SVM tuyến tính + SVM RBF trên histogram màu RGB (đối chứng HSV), có/không tách nền, KNN làm mốc.
  - **hog_svm**: HOG ("chia bin theo màu RGB", người phụ trách tự chốt cách làm).
  - **resnet18**: ResNet18 + Grad-CAM.
- Độ đo trên slide: accuracy, precision, recall, macro-F1, kèm **độ lệch chuẩn**. Tham số phải **chọn trong tập train**.
- Dàn ý slide: (1) bìa; (2) lý do; (3) bài toán; (4) sơ đồ pipeline; (5) tiền xử lý + đặc trưng (Otsu, histogram HSV/RGB, thống kê mean/skewness/energy/smoothness, **ghi rõ nguồn, số bin, số chiều**); (6) bộ phân loại; (7) dataset + thiết lập (BananaID chính, BananaImageBD kiểm định ngoài); (8) kết quả có ± std, nói rõ ánh xạ nhãn là xấp xỉ; (9) nhận xét, nhầm Half_Ripe ↔ Ripe; (10) tài liệu tham khảo.

## 2. Quyết định đã chốt

1. **`.py` là nguồn chính, notebook chỉ import và gọi.** EDA vẫn là notebook (cần hình ngay trong file).
2. Preprocessing là **package** `src/preprocessing`, chạy bằng `scripts/preprocess.py --config ...`
   hoặc gọi `run_preprocessing(cfg)` trong notebook. Cấu hình nằm ở `configs/*.yaml`, không hard-code.
3. Output preprocessing **lưu thành 1 Kaggle Dataset** để cả nhóm gắn vào, dùng **chung một cách chia**.
4. **Dữ liệu chia theo manifest** (`manifest.csv`), KHÔNG chia theo cấu trúc thư mục. Có 2 cách chia:
   - `split_mixed`: gộp 3 dataset.
   - `split_external`: BananaImageBD = `external` (kiểm định ngoài), train/val/test lấy từ 2 dataset còn lại.
   - Mỗi cách chia có thêm `cv_fold_*` (5 fold theo nhóm, trên train) để chọn tham số và tính std.
5. Mỗi ảnh có **mask Otsu** lưu sẵn (trên kênh S của HSV), để 3 người dùng chung một mask.
6. Mô hình: **một lớp wrapper chung** `BaseRipenessModel` (fit / predict / evaluate / save / load), dữ liệu
   vào là DataFrame của manifest. Có 3 nhánh kế thừa: color-histogram SVM/KNN, HOG, ResNet18.

## 3. Đã làm xong (có trong repo này)

| File | Trạng thái |
|---|---|
| `src/config.py` | xong: dataclass `Config`/`MaskConfig`, `load_config(yaml, **override)` |
| `configs/kaggle.yaml`, `configs/local.yaml` | xong |
| `src/data.py` | xong: `load_manifest`, `get_split(df, scheme, split)`, `read_rgb`, `read_mask`, `apply_mask` |
| `preprocessing/collect.py` | xong: quét thư mục, ánh xạ nhãn, đối chiếu số ảnh với EDA, đọc MD5 + dHash 256 bit + dHash 64 bit + thumbnail |
| `preprocessing/dedup.py` | xong: loại trùng MD5 / near-dup cùng nhãn, cặp khác nhãn để xem tay, gom nhóm, **so sánh hash 64 bit với 256 bit** |
| `preprocessing/split.py` | xong: chia mixed + external, cv_fold, kiểm tra rò rỉ (assert) |
| `preprocessing/segmentation.py` | xong: `otsu_mask` (S-channel → blur → Otsu → mở/đóng → giữ thành phần lớn → lấp lỗ → fallback) |
| `preprocessing/reports.py` | xong: lưới cặp ảnh, lưới QA mask |
| `preprocessing/pipeline.py` | xong: `run_preprocessing(cfg)` → `PreprocessResult` (manifest, stats, bảng, hình, **danh sách cảnh báo**) |
| `scripts/preprocess.py` | xong (trả mã thoát 1 nếu có cảnh báo) |
| `tests/test_preprocessing.py` | xong (fixture dữ liệu giả chuyển sang `tests/conftest.py`) |
| `features/color_histogram.py` | xong: 66 chiều (16 bin x 3 + 6 thống kê x 3), `feature_names`, `feature_summary`, `plot_color_features` |
| `features/cache.py` | xong: `extract_features` cache npz theo `image_id`, tách theo dấu vân tay `config_used.yaml` |
| `models/base.py` | xong: `BaseRipenessModel`, `ImageFeatureModel` (GridSearchCV + PredefinedSplit(cv_fold), 4 độ đo CV) |
| `models/svm_color.py` | xong: `ColorHistogramSVM` (linear/rbf), `ColorHistogramKNN` |
| `models/hog_svm.py`, `features/hog.py` | xong: HOG xám hoặc từng kênh R, G, B + SVM tuyến tính / RBF; notebook `hog_svm_kaggle.ipynb` chạy độc lập (không cần code repo) |
| `models/resnet18.py`, `models/gradcam.py` | **khung** cho phần ResNet18; có sẵn `train_mean_std()`, `train_class_weight()`, `load_image`, `overlay` |
| `evaluation.py` | xong: `compute_metrics`, `bootstrap_std`, `plot_confusion_matrix`, `top_confusions`, `results_table` |
| `experiment.py` | xong: `run_experiment`, `run_grid` (resume, bỏ lần đã chạy), `load_results` (gộp mọi result.json), `summarize_runs` (std giữa seed), `compare_table`, `plot_comparison`, `best_run` (chọn theo val), `prediction_grid` |
| `configs/experiments.yaml` | xong: color_svm = 8 SVM + 4 KNN; hog_svm/resnet18 = ví dụ |
| `scripts/train.py`, `scripts/compare.py` | xong |
| `notebooks/` `preprocessing`, `svm_color_histogram`, `hog_svm_kaggle`, `resnet18_gradcam`, `compare_results` | đang viết lại cho dễ đọc (xem mục 7); `hog_svm_kaggle` của người phụ trách HOG; `eda` + `legacy/` chép từ notebook cũ |
| `tests/` | **18 test pass** (`MPLBACKEND=Agg pytest -q`, ~1 phút) |

Output của preprocessing (`cfg.output_dir`):
```
manifest.csv  stats.json  config_used.yaml
images/<dataset>/<label>/<image_id>.png    # 224x224, pad replicate + resize INTER_AREA
masks/<dataset>/<label>/<image_id>.png     # 0/255
reports/  eda_check, skipped, dedup_log, removed_images, cross_label_pairs(+png),
          hash64_vs_256(+pairs csv, png), split_*, leakage, hue_thumb, hue_masked,
          mask_stats, mask_qa.png, summary_before_after
```
Cột manifest: `image_id, dataset, label, label_idx, raw_label, image_path, mask_path, group,
split_mixed, cv_fold_mixed, split_external, cv_fold_external, mask_area, mask_threshold,
mask_fallback, hue_thumb, hue_masked, md5, w, h, src_folder, src_path`.

## 4. Việc còn lại (theo thứ tự)

1. **Chạy `preprocessing.ipynb` trên Kaggle**, lưu output thành Kaggle Dataset (vd. `banana-preprocessed`), xem cảnh báo
   + `reports/mask_qa.png`, `hash64_disagreement_review.png` (mục 5).
2. **Chạy `svm_color_histogram.ipynb` trên Kaggle** → Save Version. Lấy bảng cho slide 8.
3. Phần HOG / ResNet18 hoàn thiện khung (issue #1, #2 trên GitHub) rồi chạy `hog_svm_kaggle.ipynb`, `resnet18_gradcam.ipynb`.
4. `compare_results.ipynb`: Add Input = output 3 notebook → bảng chung + biểu đồ → commit `reports/*.csv` nhỏ.

## 5. Vấn đề dữ liệu CẦN BÁO NHÓM SỚM

1. **EDA và preprocessing mâu thuẫn về số ảnh trùng của BananaID.** EDA (dHash 64 bit, ≤ 6 bit) chỉ còn
   888/1960 ảnh khác nhau và 1757 cặp gần trùng khác nhãn. Preprocessing (dHash 256 bit) gần như không loại ảnh BananaID nào.
   Ảnh BananaID nền trắng, chuối chiếm ít diện tích (≈10% pixel vàng), nên hash 64 bit có thể quá thô. Nhưng cũng có thể
   đó là nhiều ảnh chụp **cùng một quả**. Pipeline mới sinh `reports/hash64_vs_256*.{csv,png}` và cảnh báo để xem tay.
   Kết luận ảnh hưởng trực tiếp đến độ tin cậy của kết quả test.
2. **Kiểm định ngoài:** notebook gốc đưa BananaImageBD vào train, trái với slide 7. Đã thêm `split_external`.
3. **Chia theo quả:** BananaID có ID quả trong tên file (`<Giống>_<Nhãn>_<Góc>_<ID>`, 490 quả × 4 góc). Trước đây chỉ gom
   theo dHash nên 4 góc của 1 quả bị rải sang train/val/test (rò rỉ). Đã gom thêm theo `fruit_id`
   (`dedup.fruit_ids`, `assign_groups(..., same_key)`) và assert trong `leakage_report`. **Cần chạy lại preprocessing
   và cả 3 mô hình.** Hai dataset còn lại không có ID quả: slide ghi "chia theo quả (BananaID) / theo ảnh gần trùng (còn lại)".
4. Slide chưa nhắc **BananaRipeness_GitHub** (≈3462 ảnh, hơn nửa dữ liệu). Ánh xạ Class A–D → 4 mức là xấp xỉ.
   Ảnh GitHub **nền tối** (brightness ≈ 0.31), khác 2 dataset nền trắng. Cần xem `reports/mask_qa.png`: Otsu trên kênh S
   có thể kém ở dataset này. Nếu `mask_fallback` cao thì báo lại.
5. Notebook gốc: 6274 ảnh đọc → loại 41 → 6233 ảnh; hue giảm dần theo độ chín ở cả 3 dataset (gộp nhãn có cơ sở).

## 6. Quy ước

- Không commit ảnh/dữ liệu (`.gitignore`), chỉ commit code + `reports/*.csv|png` nhỏ.
- Seed 42 ở mọi nơi. Tên biến/hàm tiếng Anh, chú thích và in ra màn hình bằng tiếng Việt.
- Chạy test: `MPLBACKEND=Agg pytest -q` (dữ liệu giả, khoảng 1 phút). Trên máy dùng `.venv` (đã gitignore).
  Phải có `MPLBACKEND=Agg`: Tcl/Tk của Python trên máy này cài lỗi, matplotlib mặc định mở cửa sổ Tk thì 1 test hỏng.
- Notebook viết đơn giản: cell 1 clone, cell 2 import, `PATH = {...}` để trống cho người dùng điền (có `assert`),
  không tự tìm đường dẫn (`find_data_root`), mỗi cell một việc, mỗi bảng một cell, markdown giải thích ngắn.
- Giữ `configs/*.yaml` + `src/config.py` (người dùng đã thử ghi cấu hình thẳng trong notebook rồi bỏ, 2026-11-27).

## 7. ĐANG DỞ — cập nhật 2026-11-27 (đọc phần này trước)

**Trạng thái git:** code = `b333a95` + sửa `load_config` nhận `Path` (commit sau `95d2a2a`, cùng README / HANDOFF này).
Lỗi gốc trên Kaggle: `output_dir=Path(...)` → `cfg.save` báo `RepresenterError` vì `yaml.safe_dump` không ghi được `PosixPath`;
giờ `_from_dict` đổi `output_dir` và `dataset_dirs` sang `str`.
- `54e139a`: bỏ tên thành viên; khoá `configs/experiments.yaml` là `color_svm` / `hog_svm` / `resnet18`.
- `b333a95`: merge 8 commit HOG + SVM của người phụ trách HOG. Notebook `hog_svm.ipynb` cũ bị thay bằng
  `hog_svm_kaggle.ipynb`: chạy độc lập (không dùng code repo), lưu kết quả ở `/kaggle/working/hog_svm/`,
  **không** theo định dạng `results/<run>/result.json` → `compare_results` có thể chưa gộp được, cần báo người phụ trách HOG.
  Cũng sửa 4 notebook còn lại: bỏ qua `%load_ext autoreload` khi lỗi (Kaggle Python 3.13 thiếu module `imp`).
- `26b290b` (bỏ YAML, ghi cấu hình thẳng trong notebook) rồi `95d2a2a` (hoàn tác): người dùng thấy phiền, **giữ YAML**.

**Notebook CHƯA commit:**
- `preprocessing.ipynb`: người dùng đang tự sửa (cell clone + kiểm tra clone, `PATH` cho 3 dataset,
  `load_config("/tmp/code/configs/kaggle.yaml", dataset_dirs=PATH, output_dir=OUTPUT_DIR)`).
- `svm_color_histogram`, `compare_results`, `resnet18_gradcam`: Claude đã viết lại dạng đơn giản (cell 1 clone,
  cell 2 import, `PATH = {...}` để trống, đọc `/tmp/code/configs/experiments.yaml`), đã chạy thử `svm_color_histogram`
  trên dữ liệu giả không lỗi. Chờ người dùng đọc và tự chỉnh.

Việc tiếp theo:
1. Người dùng sửa xong notebook → commit + push (tác giả LuanLuKim <kimluanlu95@gmail.com>,
   KHÔNG co-author; push bằng `git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push`).
2. Báo người phụ trách HOG: kết quả `hog_svm_kaggle` cần lưu theo định dạng `results/<run>/result.json` để `compare_results` gộp được.
3. Issue #1, #2 trên GitHub còn ghi tên thành viên, TODO theo tên người và khoá thí nghiệm cũ: sửa body cho khớp
   (`TODO(hog)` / `TODO(resnet18)`, khoá `hog_svm` / `resnet18`).
4. Thêm vào README mục **"Nghiên cứu liên quan"** (người dùng yêu cầu: nguồn tham khảo cho 3 hướng mô hình đã có
   người dùng cho phân loại độ chín). Danh sách ĐÃ XÁC MINH qua Crossref / trang gốc:
   - *Màu + SVM:* Pardede, J., Husada, M. G., Hermana, A. N., & Rumapea, S. A. (2019). Fruit Ripeness Based on RGB, HSV,
     HSL, L\*a\*b\* Color Feature Using SVM. *ICoSNIKOM 2019*, 1–5. doi:10.1109/ICoSNIKOM48755.2019.9111486
   - *Thống kê histogram (mean, skewness, energy, smoothness) + Naive Bayes/SVM, 6 mức chín:* Kosasih, R., Sudaryanto, S.,
     & Fahrurozi, A. (2023). *IJAAS*, 12(4), 317–326. doi:10.11591/ijaas.v12.i4.pp317-326 (NB tốt nhất 86,67%)
   - *Màu / LBP / HOG + NB, LDA, SVM, 4 mức chín:* Zhuang, J., Hou, C., Tang, Y., He, Y., Guo, Q., Miao, A., Zhong, Z.,
     & Luo, S. (2019). Assessment of External Properties for Identifying Banana Fruit Maturity Stages Using Optical
     Imaging Techniques. *Sensors*, 19(13), 2910. doi:10.3390/s19132910 (HOG+SVM 82,6%; màu+SVM 99,2%)
   - *ResNet transfer learning:* Yang, L., Cui, B., Wu, J., Xiao, X., Luo, Y., Peng, Q., & Zhang, Y. (2024). Automatic
     Detection of Banana Maturity—Application of Image Recognition in Agricultural Production. *Processes*, 12(4), 799.
     doi:10.3390/pr12040799 (ResNet34/101, VGG16/19; ResNet101 99,2%)
   - *ResNet-50 (chuối lành / lỗi, không phải độ chín):* Helwan, A., Ma'aitah, M. K. S., Abiyev, R. H., Uzelaltinbulat, S.,
     & Sonyel, B. (2021). Deep Learning Based on Residual Networks for Automatic Sorting of Bananas.
     *Journal of Food Quality*, 2021, 5516368. doi:10.1155/2021/5516368
   - *CNN đơn giản, dataset thứ 3:* Chuquimarca et al. (2023), VISAPP, doi:10.5220/0011654600003417 (đã có trong README)
   - *Survey:* Rizzo, M., Marcuzzo, M., Zangari, A., Gasparetto, A., & Albarelli, A. (2023). Fruit ripeness
     classification: A survey. *Artificial Intelligence in Agriculture*, 7, 44–57. doi:10.1016/j.aiia.2023.02.004
   - CHƯA xác minh, đừng ghi nếu chưa kiểm tra: Mazen & Nashat (2019) ANN, *Arabian J. Sci. Eng.* 44, 6901,
     doi:10.1007/s13369-018-03695-5 (chỉ thấy qua trích dẫn gián tiếp).
   - **Grad-CAM cho độ chín chuối: chưa tìm được bài peer-reviewed nào.** Ghi rõ là chưa có nếu không tìm thêm được.
5. Chạy `preprocessing.ipynb` rồi `svm_color_histogram.ipynb` trên Kaggle (mục 4).

# Changelog

All notable changes to NoCode Deep Learning Studio are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and this project uses [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

## [2.1.0] - 2026-12-30

### Added
- **Batch prediction for tabular models.** In Try Your Model → Batch, load a tabular bundle, upload a CSV and pick an ID column. Every row is scored with the bundle's saved preprocessing (scaling, one-hot categories, blank cells as in training), and the results CSV (`batch_predictions_*.csv`) copies every column the model does not use (IDs, labels) unchanged, with the chosen ID first, plus `prediction`, `confidence`, `confidence_score` and one numeric `prob_<class>` column per class (classification) or the predicted value (regression). Tabular Autoencoder bundles write a per-row `anomaly_score` instead. A CSV missing a feature column is refused with the column names; unseen category values and non-numeric cells are scored and listed in the status.
- **Run record in every exported bundle.** Each bundle now includes `RUN_RECORD.md` and `run_record.json`. Together they record what was trained and on what: the dataset's name and SHA-256 fingerprint, how the data were split (method, seed, sizes), the model and parameter count, every setting, the training seed, epochs run and early stopping, the per-epoch history, the metrics and the split they were computed on, the device, and the Python and library versions. `RUN_RECORD.md` opens with a methods paragraph you can adapt for a report or paper. It also notes that metrics come from the validation split (there is no separate test set) and that GPU runs may not repeat bit for bit. Absolute paths are left out, so the record can be shared. If writing the record fails, the export still finishes and the log says why.
- **Pitfall check after every classification and regression run.** The Run summary card on the Train tab now opens with a short check for common mistakes, worked out from the validation results the run already has (training is unchanged): accuracy no better than always guessing the most common class, predictions that collapse to one class, imbalanced classes where accuracy flatters the model (with balanced accuracy and macro F1 shown beside it), a validation set too small to trust (how many points one sample is worth, and a 95% interval), near-perfect scores that suggest leakage, R² at or below 0 (worse than predicting the mean), and very few training samples per class for a deep model trained from scratch. Each finding says why it matters and what to try. Up to three show on the card; all of them go into the run record (`pitfalls` in `run_record.json`, a Pitfall check section in `RUN_RECORD.md`). sklearn models now get a summary on the card too. Clustering, anomaly detection and multi-label runs are not checked. If the check fails, the run still finishes.
- **Decision threshold with costs.** Enter what a correct catch and a false alarm are worth, see the cost at every threshold, and set the best one.
- **Fairness check.** Compare actual and predicted positive rates across the groups of any column, on the validation split.
- **Ranking in batch prediction.** Rank rows within a group, keep the top k, and see the time per file.
- **Nested JSON import.** API-style JSON (records inside wrappers, date-keyed values) loads as a flat table.
- **Language Model tab.** Label a folder of text and ask questions about documents with a model server you choose, such as Ollama or LM Studio. The API key stays in the browser session and is never saved or logged. Not tested with a real server yet.
- **Student tutorial** and weekly course pages in the documentation.

### Changed
- The first launch installs its packages with a bundled copy of uv, which is faster than pip. If uv cannot finish, the app falls back to pip.
- Batch prediction results now include `confidence_score`, the confidence as a number from 0 to 1, next to the existing `confidence` text (for example `87.3%`), which is unchanged.
- Save CSV writes the full batch results; the on-screen table shows the first 500 rows.
- A suggested bundle name follows the dataset and model you choose. It used to keep the name of the image model the app starts with, so a table's bundle could be called `image_mobilenetv3_small_classification`. A name you type is never changed.

### Fixed
- **Load Tutorial** no longer shows "not in the list of choices" errors after switching tutorials.
- A one-line JSON array loads as a table. It used to load as a single row.
- The first column of a table can now be used as a feature. It was left out of **Feature columns** for every table and time series. An ID in the first column is listed but not selected. If your table starts with a real feature, it is now selected by default, so scores can differ from 2.0.0.
- A data path or a batch folder path with quotation marks around it now works, as pasted from **Copy as path** in Windows. Tables used to load with no feature columns and no message.

### Security
- Pillow 13.0.0, Gradio 6.32.0 and transformers 5.25.0, which close known vulnerabilities.

## [2.0.0] - 2026-10-15

A stability release after a full audit: training results you can trust, data that can't be corrupted, current dependencies with no known vulnerabilities, and a notarized macOS download. It's a major version because of the breaking changes below.

### Breaking changes
- **macOS now ships as a notarized DMG instead of a .pkg.** Drag NoCode-DL to Applications. If Python 3.12 isn't installed, the app offers to install it from python.org on first launch (it asks for an administrator password). Upgrading from 1.0.x: replace the old app; your `outputs/` folder is not touched.
- **XGBoost is no longer offered or installed on macOS.** Its wheels need Homebrew's `libomp`, and with PyTorch loaded a second OpenMP runtime crashes the app. Use HistGradientBoosting instead; guided mode now recommends it. Saved configurations that name XGBoost explain the switch instead of failing.
- **Model files are loaded without running code.** Checkpoints load with `weights_only=True`, and scikit-learn bundles (pickle) load only from the app's own `outputs/` folder. Bundles downloaded or shared from elsewhere are refused; re-export them in this version, or move them into `outputs/` if you trust them.
- **Regression models scale their targets during training**, and splits are now stratified for classification. Metrics and predictions differ from 1.0.x for the same data and settings (they're now correct); retrain models you compare against.
- **Gradio 6 and transformers 5** replace Gradio 4 and transformers 4; Python 3.11 to 3.13 is required.

### Added
- HistGradientBoosting (scikit-learn's gradient-boosted trees) for tabular and time-series data on every platform, including ONNX export.
- WAV, MP3, FLAC and OGG audio decode without ffmpeg (only `.m4a` still needs it; the dataset preview warns before training).
- Exported FastAPI, Docker and CLI bundles share one inference runtime with the app, so served predictions match the app's.

### Fixed
- Stop now stops: between training batches, between cross-validation folds, and during long scikit-learn and XGBoost fits.
- Data leakage between training and validation, double subsetting, class weights with a missing class, and the warmup-cosine schedule at one epoch.
- Annotation tools no longer corrupt datasets; CSV and TSV delimiters and ID columns are detected; the quality report no longer says "Ready" when there are errors; uploaded zips are size-limited.
- One heavy job runs at a time; project settings save without losing keys; plots no longer leak memory.
- Dark mode follows the theme you pick, and the light-mode headline is readable (contrast was about 1.2:1).
- Apple Silicon: falls back to CPU when MPS is reported but unusable.
- macOS and Windows installer and launcher bugs.

### Security
- All dependencies updated; `pip-audit` reports no known vulnerabilities and gates CI, along with bandit.
- Untrusted model files can no longer run code when loaded (see Breaking changes).

---

## [1.0.11] — 2025-04-08

### Added
- Built-in tutorial datasets for all six modalities (MNIST, Iris, 20 Newsgroups, Free Spoken Digit, synthetic time-series and video)
- Batch prediction: run inference on an entire folder and download results as CSV
- Privacy badge in hero UI ("Your data never leaves this machine")
- Tutorial modality selector dropdown with live preview

### Fixed
- MPS mixed-precision training on Apple Silicon (AMP now works without GradScaler on MPS devices)
- MNIST tutorial path error in packaged installer (data now downloaded at runtime via torchvision)

### Changed
- macOS installer reduced from 44 MB → 797 KB (bootstrap model)
- Windows installer reduced from 11 MB → 2.3 MB

---

## [1.0.6] — 2025-04-05

### Added
- Signed and notarised macOS `.pkg` installer (Gatekeeper-compatible)
- Cross-compiled Windows installer built on macOS via Wine + Inno Setup
- Architecture detection: Apple Silicon vs Intel (macOS), x64 vs ARM64 (Windows)
- Executive Dashboard tab with KPI cards, primary diagnostic chart, and auto-generated action items
- Run comparison and K-fold cross-validation tabs

### Fixed
- Windows Defender false positives from batch-file launcher (replaced with PowerShell)
- `os.execv` replacement failure on Windows (replaced with `threading.Timer` + `sys.exit`)

---

## [1.0.0] — 2025-03-30

### Added
- Initial release
- Six data modalities: Image, Tabular, Text, Audio, Time Series, Video
- 40+ model architectures including ResNet, ViT, MobileNetV3, BERT, DistilBERT, Whisper, XGBoost, LightGBM
- Guided no-code workflow: Data → Model → Train → Evaluate → Dashboard → Try Your Model → Export
- ONNX export with auto-generated FastAPI server, Docker bundle, Streamlit app, and model card
- GradCAM, SHAP, and token-importance explainability
- Object detection tab (YOLOv8)
- Local-first architecture — no data leaves the machine

# NoCode Deep Learning Studio: student tutorial

This tutorial teaches you to train, evaluate and export deep learning models in NoCode Deep Learning Studio (NoCode-DL) without writing code. It is written for business students in CIS 4730 Deep Learning for Business, and it assumes no programming background. The weekly course pages in [docs/course](docs/course/index.md) tell you which part of this tutorial to use each week.

Every control name in **bold** is the exact label you will see in the app. The pictures come from the app itself and are retaken automatically when the app changes.

## Contents

1. [Install the app](#install-the-app)
2. [Find your way around](#find-your-way-around)
3. [Your first model in 10 minutes](#your-first-model-in-10-minutes)
4. [Image data](#image-data)
5. [Tabular data](#tabular-data)
6. [Text data](#text-data)
7. [Audio data](#audio-data)
8. [Time-series data](#time-series-data)
9. [Video data](#video-data)
10. [Evaluate a model](#evaluate-a-model)
11. [Try your model on new data](#try-your-model-on-new-data)
12. [Export and share a model](#export-and-share-a-model)
13. [Other tools in the app](#other-tools-in-the-app)
14. [Troubleshooting](#troubleshooting)

## Install the app

The app runs on your own computer. Your data stays on your machine, and you need an internet connection only for the first setup and for the first download of each tutorial dataset.

### macOS

1. Open the [Releases page](https://github.com/BenAmpel/NoCode-Deep-Learning/releases/latest) and download `NoCode-DL-x.x.x.pkg` (x.x.x is the version number).
2. Double-click the file and follow the installer. It works on Intel and Apple Silicon Macs.
3. If macOS says the package is from an "unidentified developer", right-click the file, choose Open, and confirm.
4. Open NoCode-DL from your Applications folder.

### Windows

1. Open the [Releases page](https://github.com/BenAmpel/NoCode-Deep-Learning/releases/latest) and download `NoCode-DL-Setup-x.x.x.exe`.
2. Double-click the file and follow the installer. It detects whether your computer is x64 or ARM64.
3. If Windows SmartScreen appears, click More info, then Run anyway.
4. Open NoCode-DL from the Start menu.

### First launch

On the first launch the app downloads Python 3.12 and installs everything it needs. This takes about 5 minutes on typical Wi-Fi. Later launches take 3 to 5 seconds. The app then opens in your web browser at `http://127.0.0.1:7860` (an address that only your own computer can reach). Leave the app running while you work, because it runs the local server behind the page.

### Install from the source code (optional)

If your instructor asks you to run the app from its source code, install Python 3.12 first, then run these commands in a terminal:

```bash
git clone https://github.com/BenAmpel/NoCode-Deep-Learning.git
cd NoCode-Deep-Learning
python3 install.py
python3 run_local.py
```

`install.py` creates a private Python environment (`.venv`) and installs the packages. `run_local.py` starts the app and opens your browser. On Windows, type `python` instead of `python3`. [SETUP.md](SETUP.md) and [docs/installation.md](docs/installation.md) have more detail.

## Find your way around

![The top of the app: workspace mode, cockpit and the tutorial loader](docs/img/tutorial/home.png)

The top of the page has four parts. Learn them first, because you will use them in every session.

- **Workspace mode**: choose **Beginner**, **Guided** or **Advanced**. Beginner hides most advanced controls (for example the hyperparameters and the run history). Guided, the default, keeps the main workflow visible. Advanced shows every control. This tutorial uses **Guided**.
- **Workspace cockpit**: a checklist of your current dataset, model, task and bundle name. The Next step card beside it tells you what to do next.
- **Tutorial modality**: pick a built-in practice dataset and click **Load Tutorial**. The app downloads the dataset if needed and fills in sensible settings.
- **Tabs:** the main workflow runs left to right through **Data**, **Model**, **Train**, **Evaluate**, **Dashboard**, **Try Your Model** and **Export & History**. The **Language Model** tab sits in the same row. Two more tabs, **Object Detection** and **Annotation Studio**, sit behind the "..." button at the right end of the tab row when your window is narrow.

The app calls a trained model plus everything needed to use it a bundle (a folder with the model file, its class labels and its preprocessing settings).

## Your first model in 10 minutes

You will train a model that predicts the species of an iris flower from four measurements (the Iris dataset, 150 rows and 3 species). It needs no download and trains in seconds on any laptop.

### Step 1: load the tutorial dataset

1. Set **Tutorial modality** to `tabular`.
2. Click **Load Tutorial**. The tutorial card confirms that the Iris tutorial is loaded, and the app fills in **Data path** and the training settings.

![The tutorial card after loading the Iris tutorial](docs/img/tutorial/tutorial-loaded.png)

### Step 2: preview the data

1. Open the **Data** tab. **Modality** is set to `tabular` and **Data path** points to `iris.csv`.
2. Click **Preview Dataset** at the bottom of the tab.
3. Read the **Dataset summary** box and the **Class distribution** chart on the right. Iris has 50 rows per species, so the bars are equal.
4. Check **Label column** (the column the model predicts, here `label`) and **Feature columns** (the columns it learns from, here the four measurements).

![The Data tab after previewing the Iris dataset](docs/img/tutorial/data-tabular.png)

The Data Quality Report below the chart lists problems such as missing values or very small classes, with suggested actions.

### Step 3: choose a model

1. Open the **Model** tab.
2. Click **Get Guided Recommendations**. The app suggests a model and explains why (for Iris it suggests a `RandomForest`).
3. For this first run, keep the tutorial's model: **Model architecture** stays on `MLP`, a small neural network. Later you can click **Apply recommendations** to train the suggested model and compare the two.
4. Leave **Task** on `classification`.

![The Model tab with guided recommendations](docs/img/tutorial/model-tab.png)

**Training mode** decides how much the model already knows. `fine-tune` starts from a model pretrained on millions of examples, so it needs less data. `from_scratch` starts from random weights, so it needs more data and more epochs (passes through the training data). The **Hyperparameters** card holds the settings that control training, such as **Learning rate**, **Batch size**, **Epochs** and **Dropout**. Keep the defaults for your first run.

### Step 4: train

1. Open the **Train** tab.
2. Check **Bundle name** (the tutorial sets `iris_tutorial`).
3. Click **Train & Export**.
4. Watch the **Training log** and the **Loss & accuracy curves**. Click **Stop** if you need to end a run early.

![The Train tab after a finished run](docs/img/tutorial/train-tab.png)

When training ends, the Run summary card describes the run in plain words, and the app saves the bundle. You do not need a separate save step.

### Step 5: read the results

Open the **Evaluate** tab. The Evaluation report at the top gives the validation accuracy (the share of held-out rows the model labeled correctly). The **Confusion Matrix** shows which species the model confuses with which. The section [Evaluate a model](#evaluate-a-model) explains every chart.

### Step 6: try a prediction

1. Open **Try Your Model**, then the **Tabular** sub-tab.
2. Click **Use detected sample** to fill **Feature values (JSON)** with a real row.
3. Click **Predict**. The app shows the predicted species and a **Confidence scores** chart.

![A tabular prediction in Try Your Model](docs/img/tutorial/try-your-model.png)

You have now loaded data, trained a model, evaluated it and used it. The next sections repeat this workflow for each kind of data.

## Image data

**Use it for:** product photos, damage claims, document scans and any task that sorts pictures into categories.

**Your own data:** put your images in one folder per class and zip the top folder.

```
dataset/
  cat/
    img001.jpg
  dog/
    img001.jpg
```

Upload the ZIP in **Upload Dataset** (the **Data path** fills in by itself) or paste the folder path into **Data path**.

**Practice dataset:** set **Tutorial modality** to `image` and click **Load Tutorial**. This loads MNIST handwritten digits (10 classes, 300 images each, about 12 MB on first use).

![The Data tab with the MNIST image tutorial](docs/img/tutorial/data-image.png)

**Settings to know:**

- **Image size**: smaller sizes (96 to 160) train faster, larger sizes (224 to 320) keep more detail.
- **Augmentation level**: random changes to training images (for example flips or color shifts) that help a model generalize. The **Split, Subset & Cleaning** section has one checkbox per change, such as **Image: horizontal flip** and **Image: rotation**.
- **Model architecture**: with `fine-tune`, choose a pretrained network such as `MobileNetV3-Small` (fast) or `ResNet50` (larger). With `from_scratch`, `TinyCNN` is the quickest start.

**What to look at:** after training, the **Grad-CAM heatmap (image / audio / video)** on the Evaluate tab colors the pixels that drove each prediction. The Sample review section shows the images the model got wrong.

## Tabular data

**Use it for:** churn, credit risk, sales or any table where each row is a case and one column is the outcome.

**Your own data:** a CSV, TSV or JSON file with one row per case. Choose the outcome in **Label column** and the inputs in **Feature columns**. Leave out ID columns, because they carry no signal.

**Practice dataset:** the Iris tutorial from [Your first model in 10 minutes](#your-first-model-in-10-minutes).

**Settings to know:**

- **Task**: `classification` predicts a category, `regression` predicts a number (for example next month's sales), `clustering` groups rows without labels and `anomaly` flags unusual rows.
- **Auto-clean tabular data**: turns on **Tabular missing-value strategy** (how to fill blanks) and **Clip extreme tabular values** (how to tame outliers). **Tabular scaling strategy** puts features on a common scale.
- **Model architecture**: `from_scratch` offers neural networks (`MLP`) and classic models (`RandomForest`, `LogisticRegression`, `HistGradientBoosting`, `XGBoost`). Classic models often win on small tables, so compare them (see Model Sweep in [Export and share a model](#export-and-share-a-model)).
- **Auto-balance class weights**: on the Model tab, makes rare classes count more when one class dominates.

**What to look at:** the **SHAP feature importance (tabular)** chart on the Evaluate tab ranks the columns that drive predictions. The Group fairness card (see [Evaluate a model](#evaluate-a-model)) works only for tabular classification.

## Text data

**Use it for:** reviews, support tickets, emails and social media posts.

**Your own data:** a CSV with one column of text and one column of labels. Set **Input text column (X)** and **Label column** after **Preview Dataset**.

**Practice dataset:** set **Tutorial modality** to `text` and click **Load Tutorial**. This loads about 1,600 posts from the 20 Newsgroups collection in three topics (space, hockey and politics).

![The Data tab with the 20 Newsgroups text tutorial](docs/img/tutorial/data-text.png)

**Settings to know:**

- **Cleaning checkboxes:** **Lowercase text**, **Remove URLs from text**, **Remove punctuation from text**, **Remove common stop words** (words such as "the" and "and"), **Remove duplicate text rows**, **Apply stemming** and **Apply lightweight lemmatization** (both reduce words to a base form). The Data Quality Lab shows each change on real rows before you train.
- **Model architecture**: `fine-tune` offers pretrained language models (`DistilBERT`, `BERT`, `RoBERTa`). `from_scratch` offers sequence models (`RNN`, `LSTM`, `BiLSTM`, `CNN-LSTM`, `Transformer`). `DistilBERT` is usually the strongest start but trains slowest on a laptop.

**What to look at:** the **Confusion Matrix** shows which topics blur together. On **Try Your Model**, the **Text** sub-tab takes any sentence in **Enter text** and shows the predicted label.

## Audio data

**Use it for:** call-center audio, machine sounds and spoken commands.

**Your own data:** one folder per class with `.wav`, `.mp3`, `.flac`, `.ogg` or `.m4a` files, zipped or as a folder path.

**Practice dataset:** set **Tutorial modality** to `audio` and click **Load Tutorial**. This downloads the Free Spoken Digit Dataset on first use (digits 0 to 9, 300 clips each).

![The Data tab with the spoken digit audio tutorial](docs/img/tutorial/data-audio.png)

**Settings to know:** the app turns each clip into a spectrogram (a picture of how loud each pitch is over time) and trains an image model on it.

- **Sample rate Hz (audio)**: how many samples per second the app reads from each clip.
- **Spectrogram image size** and **Mel bins**: the size and pitch detail of the spectrogram.
- **Audio augmentation:** **Audio: add noise**, **Audio: time shift**, **Audio: gain jitter**, **Audio: time masking** and **Audio: frequency masking**.
- **Model architecture**: `fine-tune` offers pretrained image networks such as `MobileNetV3-Small` and `ResNet18`. `from_scratch` offers `TinyCNN`.

**What to look at:** the Grad-CAM heatmap marks which time and pitch regions drove the prediction. On **Try Your Model**, the **Audio** sub-tab takes a new clip in **Upload audio**.

## Time-series data

**Use it for:** sensor readings, transactions over time, demand and price series.

**Your own data:** a CSV in one of two shapes.

1. One row per series, one column per time step and a label column (the practice dataset uses this shape).
2. One row per time step, with a timestamp in **Timestamp column (optional)** and numeric columns in **Feature columns**. **Window size (timeseries)** sets how many consecutive steps form one example.

**Practice dataset:** set **Tutorial modality** to `timeseries` and click **Load Tutorial**. This generates 600 synthetic signals in three shapes (200 each, 50 time steps).

![The Data tab with the synthetic time-series tutorial](docs/img/tutorial/data-timeseries.png)

**Settings to know:**

- **Forecast future values**: predicts a future value instead of a label. Use it with **Task** set to `regression`, and set **Forecast horizon** (how many steps ahead).
- **Lag features** and **Rolling statistics window**: add recent history and moving averages as extra inputs.
- **Sort rows by timestamp** and **Time-series missing-value strategy**: keep rows in order and fill gaps.
- **Model architecture**: sequence models (`LSTM`, `GRU`, `TCN`, `Transformer-Tiny`), window models (`MLP-Window`, `CNN1D`) and classic models (`RandomForest`, `HistGradientBoosting`, `Ridge`).

**What to look at:** for classification, the **Confusion Matrix**. For regression and forecasting, the **Regression diagnostics (Predicted vs Actual · Residuals)** chart shows how far predictions land from the truth.

## Video data

**Use it for:** short clips such as store camera footage, product demos or sports plays.

**Your own data:** one folder per class with `.mp4`, `.avi`, `.mov`, `.mkv` or `.webm` clips.

**Practice dataset:** set **Tutorial modality** to `video` and click **Load Tutorial**. This generates 90 short clips of a moving circle, square or triangle (30 per shape).

![The Data tab with the synthetic video tutorial](docs/img/tutorial/data-video.png)

**Settings to know:**

- **Frames to sample (video)**: how many evenly spaced frames the model sees per clip. More frames capture more motion but train slower.
- **Model architecture**: `fine-tune` offers pretrained video networks (`R3D-18`, `MC3-18`, `R(2+1)D-18`). `from_scratch` offers `TinyR3D`.

**What to look at:** the **Confusion Matrix** and the Grad-CAM heatmap. To find and count objects in a video (people, cars) instead of labeling the whole clip, use the [Object Detection tab](#object-detection).

## Evaluate a model

The **Evaluate** tab fills in after each training run. The app holds back part of your data for validation (20 percent by default, set by **Validation split** on the Data tab), and every number here comes from that held-out part.

![The Evaluate tab after training the Iris tutorial](docs/img/tutorial/evaluate-tab.png)

- **Evaluation report**: headline metrics such as validation accuracy and loss (the training error the model tries to shrink).
- **Classification views**: the **Confusion Matrix** (rows are true classes, columns are predicted classes, so off-diagonal cells are mistakes) and **ROC / AUC Curves** (how well the model separates each class, where an AUC of 1.0 is perfect and 0.5 is a coin flip).
- **Explanations**: the Grad-CAM heatmap for image, audio and video models, and the SHAP chart for tabular models.
- **Prediction diagnostics**: the regression chart for regression runs and the reconstruction-error chart for anomaly runs (higher error means a more unusual case).
- **Sample review**: the examples the model got wrong.
- **Clustering review**: the **t-SNE cluster visualisation** (a 2-D map of the data) for clustering runs.

### Threshold and cost

A classifier gives each case a probability. The decision threshold is the probability above which you act (for example, call a customer at risk of leaving). This card lets you put dollars on that choice for a classification model.

![The threshold and cost card](docs/img/tutorial/threshold-cost.png)

1. Pick **Positive class (the one you act on)**.
2. Enter **Value per caught positive ($)**, **Cost per false alarm ($)** and **Cost per missed positive ($)**.
3. Drag **Decision threshold (flag when P(positive) ≥ threshold)** and watch the **Score by threshold** chart, or click **Use best threshold**.

### Group fairness

For a tabular classification model, the Group fairness card compares positive rates across groups (for example by gender or region) at the threshold you set. Pick the group in **Group column**. The column can be one you left out of **Feature columns**, so you can check a model that never saw the sensitive attribute. The **Rates by group** table lists each group's rates side by side.

### Dashboard

The **Dashboard** tab puts one run on a single page for a manager: KPI cards, the most relevant diagnostic chart, an explanation chart, the training curves and plain-language recommendations.

![The Dashboard tab](docs/img/tutorial/dashboard-tab.png)

## Try your model on new data

Open **Try Your Model**. **Bundle path (select a saved bundle or paste a path)** picks the model to use. It defaults to your latest run, and **Refresh bundles** reloads the list. Each sub-tab matches one kind of data: **Image**, **Text**, **Tabular**, **Time-series** and **Audio**. Fill in the input and click **Predict**.

To score many files at once, open the **Batch** sub-tab.

1. For image, audio, text or video bundles, paste a folder into **Input folder path**.
2. For tabular bundles, upload a CSV in **Tabular CSV (tabular bundles only)** and pick its **ID column**.
3. Optionally set **Rank by (optional, tabular)** and **Top k** to keep only the top k rows per group (for example the top 3 products per customer).
4. Click **Run Batch Prediction**, then **Save CSV to outputs/** to keep the results.

![The Batch sub-tab](docs/img/tutorial/batch-prediction.png)

## Export and share a model

**Train & Export** already saves a bundle in the app's `outputs` folder: the model (`model.onnx`, plus `model.joblib` for classic tabular models), `labels.json`, `preprocessing.json`, an `inference.py` script and a run record (`RUN_RECORD.md` and `run_record.json`) that describes the data, settings and results of the run. Cite the run record when you report results.

Open **Export & History** to turn the bundle into something others can use.

![The Export & History tab](docs/img/tutorial/export-history.png)

- **Saved bundle path**: where the latest bundle lives.
- **Generate FastAPI Server**: writes a small web service (`main.py`) so other programs can send data and get predictions. The status box gives the commands to start it.
- **Generate Model Card**: writes a one-page summary of what the model does, how it was trained and how well it performs.
- **Generate Docker Bundle**: writes the files to run the service in a Docker container.
- **Export Streamlit Dashboard**: on the **Dashboard** tab, writes a small Streamlit web app (a Python dashboard) for your bundle.

### Compare runs

1. Click **Refresh History** to list **All training runs**.
2. Type run IDs into **Compare run IDs (comma-separated, e.g. 0,1,2)**.
3. Click **Compare Selected Runs** to plot them side by side.

### Find the best model automatically

On the **Train** tab, open **Cross-validation and search** (in Guided and Advanced mode).

- **K-Fold Cross-Validation**: trains the model several times on different splits and reports the average, which is more trustworthy than one split. It works for tabular and time-series data. Click **Run Cross-Validation**.
- **Random Hyperparameter Search**: tries random combinations of learning rate and dropout on tabular data. Click **Run Hyperparameter Search**.
- **Model Sweep**: trains several models with the same data and ranks them in one table. Choose **Models to train and compare**, then click **Train Selected Models**.

## Other tools in the app

### Language Model

The **Language Model** tab uses a pretrained large language model (LLM) without training one. It needs a model server, such as Ollama or LM Studio on your computer. Set **Server URL** and **Model name**, then click **Test connection**.

- **Zero-shot labeling**: labels a folder of `.txt` files with your categories. Enter **Folder of .txt files** and **Labels (comma-separated)**, then click **Label files**.
- **Ask a document (RAG)**: retrieval-augmented generation (the model answers from the passages of your document that match the question). Upload a file in **Document (.txt, .md, .pdf)**, type a **Question** and click **Ask**. Without a server you still see the retrieved passages.

![The Language Model tab](docs/img/tutorial/language-model.png)

### Object Detection

The **Object Detection** tab finds and boxes objects (people, cars, animals) with a pretrained YOLOv8 model. Weights download on first use. Choose a size in **Model** and set **Confidence threshold** (the minimum certainty to show a box).

- The **Image** sub-tab takes one picture. Click **Detect Objects**.
- The **Video** sub-tab takes a clip. Click **Detect Objects in Video** to get an **Annotated video** and a **Detection breakdown** chart of object counts.
- The **Train Custom Classifier** sub-tab trains YOLOv8 as an image classifier on your own class folders. It does not train a new object detector.

![The Object Detection tab](docs/img/tutorial/object-detection.png)

### Annotation Studio

The **Annotation Studio** tab fixes wrong labels before you train. The **Image relabel**, **Text relabel** and **Audio relabel** sub-tabs load samples, let you pick a **New label** and save it with **Save relabel**. The **Object box review** sub-tab proposes boxes for an image and saves them in YOLO format with **Save YOLO review**.

![The Annotation Studio tab](docs/img/tutorial/annotation-studio.png)

## Troubleshooting

- **An "Error" notice appears after Load Tutorial:** a known issue can show "Value: ... is not in the list of choices" when the tutorial switches models. Close the notice and click **Preview Dataset**. The dataset and settings are already loaded.
- **Train & Export fails after you switch tutorials:** a column choice from the previous dataset can stay behind (the error reads "... is not in the list of choices"). Reload the browser page, then load the new tutorial.
- **Training is slow:** lower **Epochs** or **Image size**, or turn on **Use random subset for quick experiments** in **Split, Subset & Cleaning**.
- **A control described here is missing:** check **Workspace mode**. Beginner hides the hyperparameters, the evaluation report, the export buttons and the run history.
- **Language Model says it cannot connect:** start your model server first, then click **Test connection**.
- **Something else:** open an issue on the [GitHub issue page](https://github.com/BenAmpel/NoCode-Deep-Learning/issues/new/choose) with a screenshot and the text of the error.

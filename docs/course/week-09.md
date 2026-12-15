# Week 09: Audio analysis

**Goal.** Train an audio classifier and see how the app turns sound into pictures.

## Steps in the app

1. Set **Tutorial modality** to `audio` and click **Load Tutorial**. The app downloads the Free Spoken Digit Dataset (3,000 clips of spoken digits) on first use. Click **Preview Dataset**.
2. On the **Data** tab, note **Sample rate Hz (audio)**, **Spectrogram image size** and **Mel bins**.
3. In **Split, Subset & Cleaning**, turn on **Audio: add noise** and **Audio: time shift** so the model holds up on real recordings.
4. Click **Train & Export** on the **Train** tab.
5. On **Try Your Model**, open the **Audio** sub-tab, record or upload a clip in **Upload audio** and click **Predict**.

## What to look at

- **Grad-CAM heatmap (image / audio / video)**: which time and pitch regions of the spectrogram drove each prediction.
- **Confusion Matrix**: which spoken digits sound alike to the model.
- **Your own voice:** whether accuracy holds for a speaker the model never heard.

## Business question

A call center wants to detect angry callers from their voice. What could make the model work well in testing but fail on real calls (think about microphones, accents and background noise)?

Tutorial section: [Audio data](../../TUTORIAL.md#audio-data).

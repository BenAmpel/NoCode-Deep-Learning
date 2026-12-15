# Week 05: Image, audio and video analytics

**Goal.** Train a pretrained image model and use Grad-CAM to see what it looks at. Then run the same workflow on audio and video.

## Steps in the app

1. Load the `image` tutorial and click **Preview Dataset**.
2. On the **Model** tab, set **Training mode** to `fine-tune` and **Model architecture** to `MobileNetV3-Small`. Click **Train & Export**.
3. On the **Evaluate** tab, read the **Grad-CAM heatmap (image / audio / video)**. Warm colors mark the pixels that drove the prediction.
4. Load the `audio` tutorial and the `video` tutorial in turn. Preview each and note how the **Data** tab controls change (for example **Mel bins** for audio and **Frames to sample (video)** for video).
5. Train one of them with its tutorial settings and compare its accuracy with the image run.

## What to look at

- **Grad-CAM:** whether the model looks at the digit itself or at the background. A model that relies on the background will fail on new photos.
- **Transfer learning:** how quickly a pretrained model reaches high accuracy compared with `TinyCNN` in Week 1.
- **Shared pipeline:** audio becomes a spectrogram image, so audio models reuse image networks.

## Business question

An insurer wants to sort claim photos into "minor" and "major" damage. What would you check in the Grad-CAM heatmaps before you let the model approve payments?

Tutorial sections: [Image data](../../TUTORIAL.md#image-data), [Audio data](../../TUTORIAL.md#audio-data), [Video data](../../TUTORIAL.md#video-data).

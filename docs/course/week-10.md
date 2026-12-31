# Week 10: Video detection

**Goal.** Detect and count objects in a video with a pretrained model, then compare that with classifying whole clips.

## Steps in the app

1. Open the **Object Detection** tab (behind the "..." button at the end of the tab row on narrow screens). Weights download on first use.
2. Choose a size in **Model** (Nano is the fastest) and keep **Confidence threshold** at 0.25.
3. In the **Image** sub-tab, upload a photo and click **Detect Objects**. Read the **Detection breakdown** chart.
4. In the **Video** sub-tab, upload a short clip in **Upload video** and click **Detect Objects in Video**. Watch the **Annotated video**.
5. Raise **Confidence threshold** to 0.6 and run again. Compare the counts.
6. For whole-clip labels, load the `video` tutorial and train a video classifier with **Train & Export**.

## What to look at

- **Detection breakdown**: how many objects of each class the model found.
- **Confidence threshold**: a higher threshold shows fewer boxes with fewer false alarms but more missed objects.
- **Detection versus classification:** detection boxes each object, while the video classifier gives one label per clip.

## Business question

A store wants to count shoppers who enter each hour from its door camera. Which confidence threshold would you use, and what privacy questions must the store answer before it runs this on real footage?

Tutorial sections: [Object Detection](../../TUTORIAL.md#object-detection), [Video data](../../TUTORIAL.md#video-data).

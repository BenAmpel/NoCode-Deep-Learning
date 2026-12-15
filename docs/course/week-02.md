# Week 02: Neural networks

**Goal.** See how the settings of a neural network change its training, using a multilayer perceptron (MLP, a network of fully connected layers) on the Iris table.

## Steps in the app

1. Set **Tutorial modality** to `tabular`, click **Load Tutorial**, then click **Preview Dataset** on the **Data** tab.
2. On the **Model** tab, set **Training mode** to `from_scratch` and **Model architecture** to `MLP`.
3. Train once with the defaults (**Train & Export** on the **Train** tab) and note the accuracy.
4. Change one setting at a time and train again: raise **Learning rate** tenfold, then set **Epochs** to 3, then set **Dropout** to 0.6.
5. Open **Export & History**, click **Refresh History** and use **Compare Selected Runs** to plot your runs side by side.

## What to look at

- **Loss & accuracy curves:** a learning rate that is too high makes the loss jump around. Too few epochs stops the model before the loss levels off.
- **Dropout:** randomly switching off neurons during training. Too much dropout lowers training accuracy.
- **Model architecture (parameter counts):** the chart on the Train tab shows how many weights each layer has.

## Business question

Training costs time and computing money. Which of your settings reached nearly the best accuracy in the fewest epochs, and how would you explain that trade-off to a manager?

Tutorial sections: [Your first model in 10 minutes](../../TUTORIAL.md#your-first-model-in-10-minutes), [Compare runs](../../TUTORIAL.md#compare-runs).

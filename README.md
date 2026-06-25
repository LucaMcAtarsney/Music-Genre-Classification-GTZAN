# GTZAN Genre Classification with a CNN

A from-scratch convolutional neural network that classifies 3-second audio clips into one of 10 music genres, built on the GTZAN dataset.

## Project structure

```
01_spectrogram_gen.ipynb   - Raw audio (.wav) → mel-spectrograms, saved to disk
02_data_setup.ipynb        - Train/val/test split (by track, not by chunk) + PyTorch Dataset/DataLoader
03_model.ipynb             - CNN architecture + training loop
04_evaluation.ipynb        - Confusion matrix, per-genre accuracy, loss curves
```

## Pipeline overview

1. **Audio → spectrograms.** Each 30-second GTZAN clip is split into non-overlapping 3-second chunks (9 per track, after accounting for tracks of slightly varying length), then converted to a 128-bin mel-spectrogram (`n_fft=2048`, `hop_length=512`) and log-scaled to decibels.
2. **Split by track, not by chunk.** All chunks from a single song are kept entirely within one split (train/val/test) to prevent near-duplicate audio leaking across the split and inflating validation accuracy.
3. **CNN architecture.** Three convolutional blocks (`conv → ReLU → max-pool`, channels growing 16 → 32 → 64), followed by two fully-connected layers down to 10 class scores.
4. **Training.** Adam optimizer, cross-entropy loss, with the best-performing checkpoint (by validation loss) saved separately from the final epoch's weights.

## Results

### Training vs validation loss

![Loss curve](images/loss.png)

Training loss decreases smoothly throughout. Validation loss tracks it closely for the first ~6 epochs, then diverges upward while training loss keeps falling - a clean example of overfitting. The checkpoint used for evaluation is taken from epoch 6, the point of lowest validation loss, rather than the final epoch.

### Confusion matrix

![Confusion matrix](images/confusion_matrix.png)

Classical (98%) and metal (83%) are the most reliably classified genres - both have fairly distinctive spectral signatures. Blues and rock are the weakest and the confusions are musically sensible: blues is frequently mistaken for rock, country is frequently mistaken for rock and jazz is notably confused with classical - likely due to shared use of acoustic instrumentation and the absence of a strong, distinctive rhythmic signature in both genres.

### Per-genre accuracy

![Per-genre accuracy](images/per_genre_accuracy.png)

Overall validation accuracy: **~66%** (vs. ~10% for random guessing across 10 classes).

## Known limitations / next steps

- **Overfitting** kicks in early (around epoch 6). The model has no regularization currently - **dropout** is the planned next addition to the architecture.
- **3-second chunks** may be too short to capture longer-term structural patterns (e.g. swing rhythm in jazz, song-level structure), which may partly explain some of the genre confusions seen above. Worth revisiting once overfitting is addressed, though shorter chunks currently also benefit from a larger effective dataset size (more chunks per track), a trade-off worth being deliberate about.
- **Data augmentation** (time-shifting, frequency masking) is a planned alternative/complementary approach to fighting overfitting without reducing dataset size.

## Dataset

[GTZAN Genre Collection](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) (via Kaggle).

Note: this dataset has a well-documented corrupt file, `jazz.00054.wav` which was removed prior to processing.
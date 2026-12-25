# Fruit recognition under changing image conditions

How well does a CNN trained on isolated produce recognize it in a grocery store? Two CNNs reached at least 98% accuracy on their own internal validation sets. On the same 852 grocery-store photographs, they correctly classified **87 and 50 images**. Neither model is reliable enough for grocery-store use.

## Notebooks

| Notebook | What to look at |
| --- | --- |
| [01 · Training and validation](01_Fruits_CNN.ipynb) | Steps 4 and 6 show how similar images affect the split and where errors cluster. Step 7 creates Kaggle predictions and exports the run. |
| [02 · External evaluation](02_CNN_External_Evaluation.ipynb) | Steps 8.4–8.6 show the change in image conditions, prediction patterns and confidence. Step 9 accepts an optional photo. |

The saved outputs document the original executions. The revised run export and matching checks require a fresh execution. Model weights and datasets are separate from this repository.

## Results

### Internal validation on the Kaggle dataset

| Split | Training images | Validation images | Classes evaluated | Flagged validation images | Correct | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 13,484 | 3,370 | 33 | 3,277 (97.24%) | 3,370 | 100.00% |
| Group-aware | 13,986 | 2,868 | 29 | 0 (0.00%) | 2,821 | 98.36% |

The audit found zero exact pixel duplicates across either split. It flagged a validation image when a training image of the same class had a 64-bit difference hash within three bits. This is a similarity screen. It cannot establish whether two images show the same physical fruit.

The group-aware split keeps connected sets of similar images together. Zero flags are expected under the same rule. Four classes could not meet the 15–25% validation target with whole groups. Apple Granny Smith, Cantaloupe, Grape Blue and Orange stayed in training. The validation scores cover different images and classes, so they cannot rank the models fairly.

On 5,641 unlabelled Kaggle test images the models agreed 98.01% of the time. Ground truth was unavailable, so test accuracy is unknown.

### External evaluation on the Grocery Store Dataset

Both CNNs saw the same 852 labelled test photos. The evaluation maps 24 source labels to 20 overlapping categories, combining pear and tomato varieties. All 33 outputs remain eligible. Macro F1 averages the 20 represented classes.

| Metric | Baseline CNN | Group-aware CNN |
| --- | ---: | ---: |
| Correct | 87 / 852 | 50 / 852 |
| Top-1 accuracy | 10.21% | 5.87% |
| Top-5 accuracy | 34.15% | 30.75% |
| Macro F1 | 6.71% | 3.13% |
| Mean confidence | 94.82% | 93.80% |
| Errors among predictions with at least 90% confidence | 636 / 711 | 651 / 694 |
| Expected calibration error, 10 bins | 84.61 pp | 87.93 pp |
| Predictions outside the 20 labelled categories | 287 | 483 |

Both models missed 760 of the same photos. Predicting the most frequent label, Pear, on every photo would score 108/852 (12.68%). This is a descriptive reference calculated after seeing the test labels.

**Run history.** The original comparison chart used a fixed 98.92% from an earlier run with 31 mistakes. The attached training run recorded 47 mistakes. Historical checkpoint identities cannot be verified across notebooks, so the tables describe separate executions. The revised comparison reads validation scores only from a matching checkpoint bundle.

## Why performance fell

- **Image conditions changed.** Training photos usually show one centered item on white. Grocery photos include shelves, hands, packaging, varied lighting and several products. A single image-level label can be ambiguous.
- **Similar views limit diversity.** Grouping reduced measured overlap but added no new examples. Even an isolated mango on white was classified as Pear and Banana. Background alone cannot explain the failures.
- **Predictions concentrated on a few labels.** The selected test labels did not include Cucumber Ripe, yet the models predicted it 163 and 315 times. High confidence was a poor guide to correctness.
- **The architecture may be sensitive to position.** Flattening the feature maps feeds 1,638,528 of 1,736,033 parameters into one dense layer. Training used no image augmentation. The experiment did not isolate either factor.

## Reproduce in Google Colab

1. Download [Fruit Recognition on Kaggle](https://www.kaggle.com/datasets/sshikamaru/fruit-recognition). Upload the archive to a fresh Colab runtime as `/content/fruits.zip`. The expected archive contains `train/train/`, `test/test/` and `sampleSubmission.csv`.
2. Run notebook 01 in order. A GPU helps with training. Both models start with matching weights, use 100 × 100 RGB inputs scaled to [0, 1], three convolution and pooling blocks, a 128-unit dense layer, 50% dropout and 33 softmax outputs. Adam optimizes sparse categorical cross-entropy. Validation loss selects each checkpoint.
3. Download `/content/fruit_run.zip` before disconnecting. It contains both checkpoints, class order, split records, scores and predictions.
4. Run notebook 02 in a fresh runtime. Select that ZIP at the upload prompt. The notebook checks file hashes and label order, then downloads the [Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset). Two trusted legacy Keras files also work for external evaluation alone.
5. Download `/content/external_results.zip` for predictions, reports, confusion counts, calibration tables and run metadata. The individual photo demo is optional.

The notebooks use TensorFlow/Keras, NumPy, pandas, Pillow, scikit-learn, Matplotlib, seaborn and tqdm. Seeds help reproduce splits. Training results can vary across runtimes.

## Next experiment

Define the intended input first. For single-product recognition, collect labelled crops of many distinct specimens under varied conditions and split by specimen or capture session. For shelves, locate the target item before classification. Compare realistic augmentation and global average pooling one change at a time. Reserve fresh, untouched photographs for the final evaluation because these grocery results have already informed design decisions.

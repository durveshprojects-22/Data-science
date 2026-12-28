# Landscape classification with CNNs and transfer learning

How much does a pretrained model improve scene classification over a CNN trained from scratch? On 2,997 held-out images, **EfficientNetV2B0 achieved 92.36% accuracy and 92.54% macro F1**. It made 229 errors, down from 503 for the baseline CNN, a 54.47% reduction.

[View the notebook](notebooks/landscapes_cnn.ipynb) · [Download comparison data](results/model_comparison.csv)

## Model comparison

All three models used the same cleaned splits and 150 × 150 RGB inputs. Validation loss guided checkpoint selection. The final comparison used the held-out test set.

| Model | Total parameters | Validation accuracy | Test accuracy | Test macro F1 | Test errors |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 101,894 | 82.08% | 83.22% | 83.23% | 503 |
| Improved CNN | 1,064,934 | 89.44% | 87.99% | 88.12% | 360 |
| EfficientNetV2B0 | 5,926,998 | 92.42% | 92.36% | 92.54% | 229 |

The baseline used three convolutional blocks and global average pooling. The improved CNN added depth, batch normalization, data augmentation and a pooling stage that retained a 3 × 3 grid. Because several changes were made together, their individual effects remain unknown.

The selected model used a frozen ImageNet-pretrained EfficientNetV2B0 backbone, global average pooling, dropout and a six-class softmax layer. Only the 7,686 parameters of the classification layer were trained. The lowest validation loss was 0.2065 at epoch 10.

## Dataset and leakage checks

The [Intel Image Classification dataset](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) contains six scene classes. The initial scan successfully decoded all 17,034 labelled images. Another 7,301 images had no labels and were reserved for demonstrations.

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| Buildings | 1,747 | 437 | 436 |
| Forest | 1,783 | 446 | 473 |
| Glacier | 1,899 | 475 | 552 |
| Mountain | 1,998 | 500 | 525 |
| Sea | 1,813 | 453 | 510 |
| Street | 1,899 | 474 | 501 |
| **Total** | **11,139** | **2,785** | **2,997** |

1. Compared decoded RGB pixel hashes and screened for visual similarity with pHash and dHash. A candidate pair needed one Hamming distance of at most 4 and the other at most 8.
2. Found 18 exact and 93 near-duplicate candidate pairs. Of those 111 pairs, 39 crossed the original training and test folders.
3. Grouped connected matches, gave priority to the original test split, excluded training overlaps and removed groups with conflicting labels within each remaining split. Kept one image per retained group. This excluded 110 training and 3 test images.
4. Split the cleaned training pool by class with a 20% validation share and seed 42. No detected similarity group crossed the final splits.

Similarity screening can miss related scenes or group distinct images. The cleaned test split differs from the original Kaggle split, so comparisons with published results are approximate.

## Error analysis

For the two custom CNNs, validation errors between buildings and streets fell from 149 to 69. Glacier and mountain errors fell from 128 to 98. Some scenes contain features of both categories, such as a road lined with buildings. The original labels were retained for evaluation.

On the test set, EfficientNetV2B0 misclassified 86 glaciers as mountains and 37 mountains as glaciers. Together those two directions accounted for 123 of 229 errors (53.7%).

![EfficientNetV2B0 confusion matrix for the held-out test images](plots/final_confusion_matrix.png)

The final model's confidence separated easier and harder cases on the held-out test set.

| Confidence | Images | Errors | Accuracy |
|---|---:|---:|---:|
| Above 90% | 2,279 | 38 | 98.33% |
| At or below 90% | 718 | 191 | 73.40% |

Reviewing the lower-confidence 23.96% of images would have surfaced 191 of 229 errors (83.41%) on this test set. Even the higher-confidence group contained 38 errors. A deployment threshold would need to be chosen on validation data and checked independently.

The notebook keeps the code for the photo galleries. Run the gallery cells with the dataset to view them. In a seeded sample of 16 unlabelled images, 13 predictions exceeded 90% confidence. No accuracy can be computed for those examples. Performance on photos from other sources remains untested.

## Reproduce the experiment

1. Open the project notebook in Google Colab. Upload the Kaggle archive as `/content/landscapes.zip`. The extraction cell expects `seg_train`, `seg_test` and `seg_pred` under `/content/landscapes/`.
2. Run the audit and split cells first. The notebook uses ImageHash, Pillow, NumPy, pandas, SciPy, scikit-learn, TensorFlow/Keras, Matplotlib, Seaborn and tqdm. Step 9 saves the exact file assignments to a local split manifest.
3. Run the three training sections with batch size 32. Shuffle the training dataset only. Keep validation and test images in their original dataframe order when matching predictions to labels.
4. Compare all three models on the held-out set and run the confidence analysis. Exact training results can vary across runs. The comparison CSV contains the four-decimal metrics displayed in the saved notebook.
5. Optionally run Step 9 to export the weights, plots, training histories and per-image results. Keep the exported ZIP and the raw dataset local.

For inference, resize RGB images to 150 × 150 and keep pixel values in the 0–255 range. The saved EfficientNetV2B0 model includes its own preprocessing. Output indices follow the order `buildings, forest, glacier, mountain, sea, street`.

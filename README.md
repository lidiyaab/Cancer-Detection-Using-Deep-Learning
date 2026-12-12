# Cancer Detection Using Deep Learning

Can a model identify tumor tissue in the center of a lymph node image? We compared a small convolutional neural network (CNN) with a pretrained ResNet18. The fine-tuned ResNet18 correctly classified **483 of 600 held-out patches (80.5%)**. It found 206 of the 243 positive patches and missed 37.

[View the notebook and saved outputs](./cancer_detection.ipynb)

## Group members

| Name | Student ID |
|---|---|
| Lidiya Abreham | GSR0098/19 |
| Nafiyad Menberu | GSR0117/19 |
| Rediet Seleshi Tsega | GSR0225/19 |
| Nebiyu Yonas | GSR0238/19 |

## Dataset and experimental design

The [Kaggle Histopathologic Cancer Detection dataset](https://www.kaggle.com/competitions/histopathologic-cancer-detection/data) contains 220,025 labeled RGB patches. Each measures 96 × 96 pixels. Label 1 means the central 32 × 32 pixels contain some tumor tissue. Label 0 means that region is clear of annotated tumor tissue.

We sampled 4,000 patches, preserving the class proportions with stratified sampling and a split seed of 42. Both models used the same groups.

| Group | Patches | Purpose |
|---|---:|---|
| Training | 2,800 | Learn the model weights |
| Validation | 600 | Compare models using F1 |
| Test | 600 | Assess the selected model |

## Model training

- **Small CNN.** We scaled RGB values to 0–1 and used two convolutional blocks with 8 and 16 filters. Each block applies ReLU and max pooling. A linear layer produces two class scores. We trained with stochastic gradient descent.
- **ResNet18.** We applied the preprocessing supplied with the ImageNet weights, froze the pretrained layers and trained a new two-class output layer for one epoch with Adam at a learning rate of 0.001.
- **Fine-tuning.** We trained the last residual block and the output layer for one more epoch with Adam at 0.00001. Both models used batches of 32 and cross-entropy loss.

## Validation results

| Model | Accuracy | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Small CNN | 59.5% | 0.0% | 0.000 | 0.683 |
| ResNet18 with trained output layer | 80.8% | 74.9% | 0.760 | 0.881 |
| Fine-tuned ResNet18 | 82.0% | 81.1% | 0.785 | 0.903 |

At the higher-score decision rule, the small CNN called every validation patch negative. Fine-tuning increased the number of positive patches found from 182 to 197 and increased false alarms from 54 to 62. We selected the fine-tuned model because it had the highest validation F1.

## Final test results

| Accuracy | Precision | Recall | F1 | ROC AUC |
|---:|---:|---:|---:|---:|
| 80.5% | 72.0% | 84.8% | 0.779 | 0.905 |

| Dataset label | Predicted negative | Predicted positive |
|---|---:|---:|
| Negative | 277 | 80 |
| Positive | 37 | 206 |

The model flagged 286 patches, including 80 false alarms. The split used image IDs. Patches from the same slide or patient may appear in different groups, so evaluation on independent slides or patients remains an open question. This classroom project evaluates patch classification.

## Run the notebook on Kaggle

1. Download the notebook above and import it into a Kaggle notebook. The code uses Python, PyTorch, torchvision, pandas, NumPy, Pillow, Matplotlib and scikit-learn.
2. Attach the competition data linked above. Confirm that the input includes `train_labels.csv` and the `train` folder of TIFF images.
3. Download the [official ResNet18 weights](https://download.pytorch.org/models/resnet18-f37072fd.pth) and attach the file as a Kaggle input. Keep the filename `resnet18-f37072fd.pth`.
4. Run the cells in order. The notebook locates both inputs under `/kaggle/input`. The split uses a fixed seed, while random initialization and batch order can change training results across runs.
5. Open `/kaggle/working` for the trained weights, test predictions and confusion matrix. The demonstration cell reloads the final model and displays a held-out patch with its label and prediction.

The tables above summarize the saved notebook run. The final model file is `resnet18_finetuned_final.pt`, and the per-image results are in `final_test_predictions.csv`.

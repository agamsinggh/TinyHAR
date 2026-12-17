# TinyHAR — Efficient Human Activity Recognition

A software-only B.Tech team project investigating model compression through **knowledge distillation** and **full INT8 post-training quantisation**.

## Highlights

- **94.23%** classification accuracy on 2,947 official test samples
- **21.91 KiB** serialized INT8 model
- **96.99%** smaller than the FP32 teacher
- Interactive Gradio comparison of four models on identical test inputs

## Recorded results

| Model | Accuracy (%) | Weighted F1 (%) | Model size (KiB) | Median latency (ms) |
|---|---:|---:|---:|---:|
| Teacher | 94.57 | 94.54 | 727.31 | 0.0816 |
| Normal Student | 93.59 | 93.56 | 74.71 | 0.0407 |
| Distilled Student | 94.20 | 94.18 | 74.76 | 0.0407 |
| TinyML INT8 | 94.23 | 94.22 | 21.91 | 0.0682 |

The INT8 model achieved an observed **+0.64 percentage-point** gain over the normal student and 70.69% storage reduction relative to the distilled FP32 student. These results come from one saved notebook run, not a statistical guarantee. Model size refers to TFLite file storage; latency includes the Python inference wrapper on the Colab host.

![Model comparison from the recorded experiment](results/performance_comparison.png)

## Methodology

1. **Dataset:** UCI HAR Using Smartphones, 30 participants, 10,299 rows and 561 engineered features per row. Six activities: walking, walking upstairs, walking downstairs, sitting, standing and laying.
2. **Preparation:** GroupShuffleSplit separates training and validation by subject (5,551 and 1,801 rows). Fit StandardScaler only on training data. Preserve the official 2,947-sample test partition.
3. **Teacher:** MLP 561 → 256 → 128 → 64 → 6.
4. **Baseline:** MLP 561 → 32 → 16 → 6, trained with hard labels.
5. **Distillation:** matched student architecture and initial weights; temperature 4, alpha 0.3. Combine sparse cross-entropy with temperature-scaled KL divergence against frozen teacher logits.
6. **Quantisation:** convert the distilled model to full INT8 TFLite using up to 500 representative training rows. Compare all four TFLite models.
7. **Dashboard:** select a held-out sample and compare predictions and confidence; inspect aggregate metrics and confusion matrix.

![INT8 confusion matrix](results/tinyml_confusion_matrix.png)

[Validation accuracy curves](results/validation_comparison.png) · [Recorded metrics CSV](results/model_comparison.csv) · [Evidence notes](results/README.md)

## Run in Google Colab

1. Download [TinyHAR.ipynb](TinyHAR.ipynb) and upload it to [Google Colab](https://colab.research.google.com/).
2. Choose a CPU runtime (GPU optional for training). Run the cells in order.
3. The notebook downloads the public dataset, trains the models, converts them to TFLite and generates comparisons.
4. Use the optional export cell to package the regenerated model files and preprocessing metadata before the dashboard launches.
5. Open the temporary Gradio link if using the interactive demo. It is not permanent hosting.

The uploaded notebook originally ran with TensorFlow 2.21.0. Other package versions were not recorded; requirements.txt lists the dependencies. TensorFlow Lite's Python interpreter may emit a deprecation warning. The release notebook has been reviewed and syntax-checked, but not newly executed end to end. Trained model binaries are not embedded; regenerate them in Colab.

## Technologies

Python, TensorFlow/Keras, TensorFlow Lite, scikit-learn, NumPy, pandas, Matplotlib, Seaborn, Gradio.

## Scope and limitations

This project uses precomputed sensor features, not live signals. It demonstrates a compact classifier and a software comparison, not measured microcontroller deployment, RAM or energy savings. Results are from one recorded run and are not evidence of statistical significance. The pretrained teacher is not required for student inference. Hardware testing and a more extensive repeated experimental study are future work.

## References

- [UCI HAR dataset (DOI: 10.24432/C54S4K)](https://doi.org/10.24432/C54S4K)
- [Hinton, Vinyals and Dean (2015), Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531)
- [Jacob et al. (2018), Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)

## Contributors

Developed as a team B.Tech project.

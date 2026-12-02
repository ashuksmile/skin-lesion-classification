# Viva and Presentation Guide

Fill in your **own** numbers wherever you see `[YOUR RESULT]`. Never quote a number you did not obtain.

---
## A. Ready-to-speak explanations

### 2-minute explanation
"My project classifies dermoscopic skin-lesion images into seven categories using deep learning, gives a transparent risk score, and explains each prediction with Grad-CAM. I used the public HAM10000 dataset with 10,015 images. Because the same lesion can appear in several images, I split the data by lesion ID, stratified by class, so no lesion appears in both training and test sets; the code checks this automatically. I trained and compared three models under identical conditions: a custom CNN, and ResNet50 and EfficientNet-B0 with transfer learning. Since the data is highly imbalanced, with nevi about two thirds of images, I used class-weighted loss and judged models by macro-F1 and melanoma sensitivity rather than accuracy alone. The best model reached [YOUR RESULT]. For each image the system outputs probabilities, a prototype risk score computed as a weighted sum of probabilities, and a Grad-CAM heat-map. Everything is available in a Streamlit app that performs real inference. This is a research prototype, not a diagnostic tool."

### 5-minute explanation (structure)
1. **Motivation (30 s)**: skin cancer, early detection, dermoscopy needs expertise.
2. **Problem and gap (45 s)**: leakage, black-box predictions, no graded output, reference-paper limitations.
3. **Data (45 s)**: HAM10000, 7 classes, imbalance, lesion-level split, preprocessing and augmentation.
4. **Models (60 s)**: custom CNN, ResNet50, EfficientNet-B0; two-stage transfer learning; AdamW, scheduler, early stopping.
5. **Risk score and Grad-CAM (60 s)**: formula, bands, safeguards, three different quantities; Grad-CAM mechanism.
6. **Results (45 s)**: table, melanoma sensitivity, confusion matrix, honest caveats `[YOUR RESULT]`.
7. **Demo, limitations, future work (15 s)**.

### Problem statement
Given a dermoscopic image, classify it into one of seven lesion types, evaluate it without data leakage, summarise the concern in an interpretable score, and show what the model looked at.

### Methodology
Lesion-grouped stratified split, resize/normalise, augment, class-weighted loss, two-stage transfer learning, selection by validation macro-F1, one-time test evaluation, then risk scoring and Grad-CAM on the selected model.

### Research gap
Many studies do not say how duplicate images of one lesion were handled; many give no explanation; graded outputs are rarely separated from confidence; and the reference smart-bandage paper reports no standard ML metrics or training protocol. I address these with a leakage-free split, Grad-CAM, a transparent risk module and a fully scripted, seeded pipeline.

### Why the project is useful
It shows how to build a trustworthy medical-imaging pipeline: honest evaluation, explainability, calibrated language about risk, and reproducibility. It could support education and triage research, but not diagnosis.

### Why these models
Custom CNN = from-scratch baseline that shows the value of transfer learning. ResNet50 = standard, well-understood strong baseline. EfficientNet-B0 = high accuracy per parameter, suits limited compute (about 5.3 M vs 25.6 M parameters in ImageNet-1k form).

### Challenges and how the project handles them
| Challenge | Handling in the project |
|---|---|
| Severe class imbalance | Class-weighted loss, macro-F1 for selection, per-class sensitivity |
| Duplicate lesions causing leakage | Lesion-grouped stratified split + assertion |
| No patient ID | Lesion-level split, stated as a limitation |
| Limited compute | Pretrained models, mixed precision, Colab notebook, smoke test |
| Over-confident softmax | Confidence separated from risk score, low-confidence flag |
| Explaining without over-claiming | Grad-CAM caveat; disclaimer in app and paper |
| Windows data-loader problems | `num_workers=0` default on Windows |

(Add real difficulties you met while running the experiments.)

---
## B. Viva questions and answers (50)

### Computer vision and CNN basics
1. **What is computer vision?** The field that enables machines to interpret images/video, e.g. classification, detection, segmentation.
2. **What is a CNN?** A neural network that uses convolutional layers with shared, local filters to learn spatial feature hierarchies from images.
3. **What is convolution?** Sliding a small kernel over the image and computing a weighted sum at each position to produce a feature map; it detects local patterns such as edges.
4. **Why CNNs instead of fully connected networks for images?** Weight sharing and local connectivity drastically cut parameters, give translation equivariance, and exploit spatial structure.
5. **What is pooling and why use it?** Down-sampling (max or average) that reduces spatial size and computation and adds small-shift invariance. Global average pooling collapses each feature map to one value.
6. **What are stride and padding?** Stride is the kernel step size; padding adds border pixels so the output size can be preserved.
7. **Name common activation functions and why ReLU is popular.** Sigmoid, tanh, ReLU, SiLU. ReLU `max(0,x)` is cheap, avoids vanishing gradients for positive inputs, and gives sparse activations. Softmax is used at the output for class probabilities.
8. **What does batch normalisation do?** Normalises layer activations per mini-batch and learns scale/shift; it stabilises and speeds up training and acts as mild regularisation.
9. **What is dropout?** Randomly zeroing activations during training to reduce co-adaptation and over-fitting; disabled at inference.

### Transfer learning and architectures
10. **What is transfer learning?** Reusing a network trained on a large dataset (ImageNet) as the starting point for a new task, so features need not be learned from scratch.
11. **Why does it help here?** HAM10000 is only ~10k images; pretrained low-level features (edges, textures) transfer, giving faster, more stable training and usually better generalisation.
12. **What is feature extraction vs fine-tuning?** Feature extraction freezes the backbone and trains only the new head; fine-tuning also updates the backbone. I use both: stage 1 frozen, stage 2 fine-tuning at a lower learning rate.
13. **Why a lower learning rate for fine-tuning?** To avoid destroying the pretrained weights with large updates.
14. **Explain ResNet50.** A 50-layer network built from bottleneck residual blocks (1x1, 3x3, 1x1 convs) with skip connections `y = F(x) + x`, which ease optimisation of deep networks and mitigate vanishing gradients.
15. **Explain EfficientNet-B0.** A baseline found by neural architecture search using MBConv blocks with squeeze-and-excitation; EfficientNet scales depth, width and resolution together (compound scaling). B0 is the smallest.
16. **Why 224x224 inputs and ImageNet normalisation?** The pretrained models were trained that way; matching the statistics keeps the learned features meaningful.
17. **Why a custom CNN at all?** As a baseline to show how much pretraining helps and to demonstrate understanding of CNN design.

### Data, preprocessing, imbalance
18. **Why HAM10000?** Public, well documented, 10,015 dermoscopic images, 7 classes, metadata with lesion IDs, widely used for comparison.
19. **What are its weaknesses?** Strong imbalance, mostly light skin, limited sources, duplicate images per lesion, about half the labels not histopathology-confirmed, no patient ID.
20. **What is data leakage and how did you prevent it?** Information from test data influencing training; here, near-identical images of the same lesion on both sides. I split by `lesion_id` (stratified by diagnosis) and assert zero overlap.
21. **Why not patient-level splitting?** The dataset has no patient ID; lesion ID is the finest available key. I state this as a limitation.
22. **What is data augmentation and which did you use?** Random transforms that create varied training samples: rotation, flips, crop/zoom, brightness/contrast jitter. Not applied to val/test.
23. **Why vertical flips and rotations are fine for dermoscopy?** Lesions have no canonical orientation.
24. **Why not augment the test set?** It would add randomness to the measurement and break comparability.
25. **How did you handle class imbalance?** Inverse-frequency class weights `N/(K n_c)` in the loss; optional weighted sampler (never both); macro-F1 for model selection.
26. **Why not just oversample/duplicate rare images?** It can cause over-fitting to the few examples; weights/augmentation are lighter. The sampler is offered as an ablation.

### Training and over-fitting
27. **What is over-fitting and how do you detect it?** The model fits training data but generalises poorly; detected by training loss falling while validation loss rises / gap between train and validation metrics.
28. **How did you reduce over-fitting?** Augmentation, dropout, weight decay, pretrained weights, early stopping, small learning rate fine-tuning.
29. **What optimiser did you use?** AdamW: Adam with decoupled weight decay.
30. **What does ReduceLROnPlateau do?** Reduces the learning rate when the monitored metric (val macro-F1) stops improving.
31. **What is early stopping?** Stop training when validation performance has not improved for a set number of epochs, and keep the best checkpoint.
32. **Why select on macro-F1 and not accuracy?** Accuracy is dominated by the nevus class (~67%); macro-F1 weights all classes equally.
33. **Why use a validation set and a separate test set?** Validation guides choices (early stopping, checkpoint); the test set is used once for an unbiased final estimate.

### Metrics
34. **What is a confusion matrix?** A table of true vs predicted classes; diagonal = correct; off-diagonals show which classes are confused.
35. **Precision vs recall?** Precision = TP/(TP+FP): of predicted positives, how many are right. Recall = TP/(TP+FN): of actual positives, how many are found.
36. **Sensitivity and specificity?** Sensitivity = recall (true positive rate). Specificity = TN/(TN+FP) (true negative rate). For melanoma, high sensitivity is crucial.
37. **F1, macro-F1, weighted-F1?** F1 is the harmonic mean of precision and recall. Macro averages classes equally; weighted averages by support.
38. **What is ROC-AUC and how is it used for multiclass?** ROC plots TPR vs FPR across thresholds; AUC is the area under it (probability a random positive scores above a random negative). Multiclass: one-vs-rest per class, then average.
39. **When can AUC be misleading?** With heavy imbalance it can look high even when precision at useful thresholds is poor; therefore I also report F1, sensitivity, specificity.
40. **Why report a bootstrap confidence interval?** Test sets for rare classes are small; intervals show whether model differences are meaningful.

### Grad-CAM and risk scoring
41. **How does Grad-CAM work?** It takes gradients of the class score w.r.t. the last conv feature maps, averages them to get channel weights, forms a weighted sum of the maps, applies ReLU, up-samples and overlays the map.
42. **What does it tell us and not tell us?** It shows regions that influenced the prediction; it does not prove clinically valid reasoning and can highlight artefacts (rulers, hair, borders).
43. **Which layer did you use?** Last conv block: `layer4[-1]` for ResNet50, `features[-1]` for EfficientNet-B0.
44. **Explain your risk score.** `R = 100 Σ w_c p_c` with larger weights for mel, bcc, akiec; bands Low/Moderate/High; melanoma safeguard; low-confidence flag.
45. **Confidence vs risk score vs clinical risk?** Confidence = max softmax probability about the label; risk score = weighted summary I defined; clinical risk = determined by a clinician. They must not be confused.
46. **How did you choose the weights? Are they validated?** They are author-defined from a coarse malignant > pre-malignant > benign ordering; not validated or derived from outcomes. This is a stated limitation; future work is to learn/validate them with clinicians.
47. **Is softmax confidence a true probability?** No, deep nets are often over-confident; calibration (e.g. temperature scaling) would be needed.

### Limitations and general
48. **What are the main limitations?** Single dataset, limited skin-tone diversity, no external validation, lesion-level not patient-level split, uncalibrated outputs, heuristic weights, no clinical metadata.
49. **How is your work different from the reference paper?** The reference is a smart-bandage sensor system with AI for wound care; its text reports no standard ML metrics or training protocol. Mine is an image-based dermoscopy classifier with a leakage-free split, quantitative evaluation, explainability and reproducible code. It is an adjacent, not a directly comparable, study.
50. **Can this be used clinically?** No. It is a research prototype; any real use would need prospective clinical validation, regulatory approval and diverse data.

### Bonus quick answers
- **Why random seed?** Reproducibility of splits and initialisation.
- **Why mixed precision?** Faster training and lower memory on GPUs.
- **Why softmax?** Converts logits to a probability distribution over classes.
- **Why cross-entropy?** Negative log-likelihood for multiclass classification; weighted version handles imbalance.
- **What would you do with more time?** External validation, calibration, metadata fusion, ensembles, multi-seed runs.

# Waste Classification Recycling Helper

**Ibrahim Hasan — ITAI 1378 — Tier 1.**

This local app estimates the material of one photographed waste item: cardboard, glass, metal, paper, plastic or trash. It provides the top three model scores and a review cue, then asks the user to check local disposal rules. It does not determine municipal recyclability, detect multiple objects or operate a robot.

## Blueprint

**Problem.** Household and classroom users can struggle to identify the material of crumpled, dirty or mixed waste. A material estimate gives them a starting point for checking the appropriate local disposal rules.

**Solution.** A user uploads one centered waste-item photo to a local browser app. A classifier returns its estimated material and ranked alternatives so the user can review the suggestion.

**Tier 1 and technical approach.** One supervised image classifier solves one material-recognition task, keeping the scope feasible on existing hardware. PyTorch and torchvision provide a frozen MobileNetV3 Small feature extractor with a trainable six-category head.

**Data plan.** Use [TrashNet](https://github.com/garythung/trashnet) by Gary Thung and Mindy Yang: 2,527 source images labeled cardboard, glass, metal, paper, plastic or trash. Audit decoded-pixel duplicates and label conflicts before a stratified training/validation/test split. The audit excludes six conflicting-label files, leaving 2,521 images. Source details are in [data/README.md](data/README.md).

| Success measure | Target | Evaluation plan |
|---|---|---|
| Primary: classification accuracy | At least 85% | Held-out stratified test set, after validation-only model selection |
| Secondary: latency | Under 1 second per image | Warm local CPU, including image decoding and prediction |

### Milestone plan

The week numbers follow the assignment's 16-week planning template. Actual submission deadlines are those shown in Canvas. This is the project plan, not a record of historical completion dates.

| Week | Phase | Goal / evidence | Deliverable |
|---|---|---|---|
| 10 | Blueprint | Scope, data source and success targets | Proposal slides |
| 11 | First working demo | A pretrained model processes a few real images end to end | Basic application |
| 12–13 | Make it yours | Train the waste-category head and add application logic | Saved checkpoint and app |
| 14 | Improve and measure | Held-out metrics, confusion matrix and failure analysis | Evaluation report |
| 15 | Package and present | Code, README, narrated demo, slides and presentation | Final project delivery |

The first demo precedes full dataset preparation and classifier training. The [proposal slides](docs/proposal.pdf) summarize this blueprint. Risks, alternatives and compute costs appear below; the [AI usage log](docs/AI_usage_log.md) records the assistance used.

## Measured result

Actual training and test run completed December 6, 2026. **329/381 held-out images correct, 86.35% accuracy, macro F1 0.843.** The original targets were at least 85% accuracy and below one second per image. A randomized CPU application benchmark on Apple M5 measured **33.7 ms median and 35.2 ms p95** across 50 images after five warmups. This excludes startup and browser/HTTP overhead. Results apply to this TrashNet split. A 95% Wilson accuracy interval is 82.5–89.4%, and household-photo performance is unmeasured.

**Repository:** https://github.com/HonestAbeLabs/waste-classifier-itai1378

The repository contains the model, runnable source, test evidence, screenshots and presentation documents.

## Demo

[Watch the narrated app demonstration](https://drive.google.com/file/d/1DDmQb8vZhhZ3BBVeq173yayb6AOGRAub/view). The video shows a correct plastic classification and a trash-to-paper error. On-screen corrections clarify the dataset label and the meaning of the model score.

## Run the saved model

Use Python with the pinned dependencies in requirements.txt. The observed run used Python 3.14.3 on macOS arm64. Other versions/platforms have not been verified.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/infer.py results/demo_images/plastic10_success.jpg
python src/app.py
```

Open **http://127.0.0.1:8138**. Choose a photo, then select **Classify image**. Try `results/demo_images/trash89_failure.jpg` to show a real failure. Stop with Ctrl+C. The checkpoint is included in models/waste_classifier.pt and inference requires no network or API key. The server binds only to loopback. Images are processed in memory and not saved by the app.

The app accepts supported Pillow formats through an upload control, enforces a 10 MB limit, returns errors for invalid images, and displays a review suggestion below a 0.70 model score. Scores are uncalibrated. The threshold is a heuristic and does not prevent confident mistakes. Use one centered object; the center crop can remove edge information.

## Reproduce training and checks

```bash
python src/train.py
python tests/verify_pipeline.py
python src/benchmark.py
```

First training downloads the public TrashNet archive and official torchvision pretrained weights if missing. Network access is necessary for this step. On systems with Python certificate issues, configure the trusted certificate store or download the official files with a certificate-verifying HTTPS client. Never disable TLS verification. The archive SHA-256 is recorded in results/metrics.json. If a feature cache does not match the data/model fingerprint, remove data/features.pt and rerun.

The split manifest identifies every retained file and exact-pixel hash. Training uses seed 1378 with approximately 70/15/15 stratification: 1,762 train, 378 validation, 381 test. Raw images are preserved. Three conflicting-label groups, six files total, are excluded completely before splitting. See data/README.md and results/data_audit.json.

The model freezes ImageNet MobileNetV3 Small, extracts 576 features, standardizes with training statistics only, and trains weighted cross-entropy heads with AdamW. The linear candidate reached 83.60% validation accuracy. The 128-unit ReLU/dropout (0.3) head reached 87.04%, selected at epoch 35. Learning rate 0.003, MLP weight decay 0.1, batch size 128, early-stopping patience 25, maximum 180 epochs. The pretrained crop is 224×224 after resize to 256. No augmentation or backbone fine-tuning was performed. The test split is used only after model selection. Backbone feature extraction is frozen even when processing validation/test images.

Verification checks exact-hash isolation, complete conflict exclusion, reconciled counts, test manifest/prediction equality, recomputed accuracy, six category checkpoint predictions, invalid image handling and an actual loopback HTTP round trip. `results/verification.json` records the passed checks. `results/app_latency.json` is the application benchmark used in the presentation. The initial class-ordered training-loop timing in metrics.json is retained for transparency, not used as the primary speed claim.

## Evaluation and limitations

| Class | Test support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| cardboard | 61 | 0.919 | 0.934 | 0.927 |
| glass | 75 | 0.805 | 0.933 | 0.864 |
| metal | 62 | 0.877 | 0.806 | 0.840 |
| paper | 90 | 0.910 | 0.900 | 0.905 |
| plastic | 72 | 0.875 | 0.778 | 0.824 |
| trash | 21 | 0.682 | 0.714 | 0.698 |

The majority-class baseline is 23.62% accuracy. There are 52 wrong predictions. Nine plastic images become glass, and seven metal images become glass. The tissue in trash89.jpg is predicted paper with a score above 99.99%, illustrating score overconfidence and possible category ambiguity. Such examples support hypotheses about failure causes, not proof that source labels are wrong.

Exact duplicates are removed, but near-duplicates and photographs of the same physical object may remain across splits. The source lacks object identity groups. TrashNet has mostly isolated objects and light backgrounds, limited trash examples and limited environmental diversity. There is no independently collected household test set, no external benchmark and no hardware test. The sample interval assumes independent images and may be optimistic if related images remain.

Next steps: collect new household photos, group by physical object, improve trash/plastic coverage, calibrate scores on separate validation data and evaluate on a fresh test set. Do not tune on the reported test split.

## Project files

- `src/`, `models/`, `tests/`: runnable implementation, checkpoint and checks.
- `results/`: split manifest, data audit, predictions, class metrics and measured evidence.
- [docs/AI_usage_log.md](docs/AI_usage_log.md): eight documented AI assistance activities and applied changes.
- `docs/presentation.pdf` and `docs/proposal.pdf`: final presentation and corrected blueprint.
- `docs/PROVENANCE.md`: proposal, dataset and pretrained-model attribution.
- `data/README.md`: source, exact duplicate exclusions and dataset retrieval.

## Milestones and risks

The project phases are scope definition, an initial demonstration, six-class training, evaluation, then packaging and presentation. The implementation and evaluation artifacts record the work completed on December 6, 2026.

Risk: accuracy drops on household photos. Plan B: collect representative images and expose uncertainty/review. Risk: limited compute. Plan B: freeze the pretrained backbone and fit a small head. The local workflow uses existing hardware and open-source software with no paid API cost. No robotics dependency is required for this Tier 1 project.

## Attribution and AI use

Concept reference: the earlier proposal by **Muhammad Ayan Syed**. OpenAI Codex assisted with implementation, debugging, evaluation and writing; specific uses and applied changes are recorded in the [AI usage log](docs/AI_usage_log.md).

TrashNet: Gary Thung and Mindy Yang, https://github.com/garythung/trashnet. Preserve `docs/licenses/TrashNet-MIT.txt`. Model: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html. Source references accessed December 6, 2026.

## Supporting presentations

[Final presentation PDF](docs/presentation.pdf) and [editable slides](deliverables/FP_Hasan_Ibrahim_ITAI1378.pptx); [design proposal PDF](docs/proposal.pdf) and [editable slides](deliverables/MD_Hasan_Ibrahim_ITAI1378.pptx).

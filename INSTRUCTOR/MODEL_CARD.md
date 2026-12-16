# Model card: instructor class sorter (Model A), camp v2026.1

The instructor model is the Day 2 fallback (`camp use-instructor-model`) and the reference every team's model is compared with. It answers "which bin?" for one photo of one minifigure: one of 5 classes plus a confidence.

## Result (frozen, balanced test set)

From the `train-smoke` run on commit ce0f3b9 (GitHub Actions run 49025496369, artifact `instructor_model`), the last run on the Plan 2 branch:

| Measure | Value |
|---|---|
| Balanced accuracy (20 test photos, 4 per class) | **0.35** (7 of 20), 95% interval about 0.18 to 0.57 (Wilson) |
| Chance (5 classes) | 0.20 |
| Per class | droids 0.00, helmets 0.75, jedi_sith 0.25, aliens 0.50, humans 0.25 |
| Training / validation / test photos | 80 / 16 / 20 (7 photos dropped by the data check) |
| Epochs run | 13 of up to 40 (early stopping, patience 5) |
| Training time | under the 10-minute bar, on a CPU runner |

**Confusion** (rows = true class, columns = predicted, order droids, helmets, jedi_sith, aliens, humans):

| true \ predicted | droids | helmets | jedi_sith | aliens | humans |
|---|---|---|---|---|---|
| droids | 0 | 3 | 1 | 0 | 0 |
| helmets | 0 | 3 | 0 | 1 | 0 |
| jedi_sith | 0 | 3 | 1 | 0 | 0 |
| aliens | 0 | 1 | 1 | 2 | 0 |
| humans | 0 | 3 | 0 | 0 | 1 |

**What it means:** the model beats chance, but not by much, and the test set is small (20 photos), so the interval is wide. It over-predicts "helmets": 13 of 20 test photos were called helmets. It never answered "droids". Read every team result with this in mind: a team model that beats 0.35 on the same test set is genuinely better than the instructor model.

## The model

- **Base:** MobileNetV2 (ImageNet weights), frozen; input 224 × 224.
- **Head:** global average pooling → Dense 128 (ReLU) → Dropout 0.5 → Dense 5 (softmax).
- **Augmentation, training only:** horizontal flip, rotation ±5% with a white fill. It is off at prediction time; a test pins this.
- **Training:** learning rate 1e-3; balanced class weights (droids 3.2, helmets 0.42, jedi_sith 1.45, aliens 1.23, humans 1.23); seed 42.
  - Instructor run: up to 40 epochs, patience 5.
  - Students: 10 epochs, patience 3.

## Data

- **Training:** the starter set plus open-licensed web photos (`add-web-photos`), de-duplicated by image content.
- **Split by figure, never by photo.** Validation figures come from the training figures of classes with 3+ training figures. The test set is used only for the final score.
- **Test set:** `DATA/test_set.csv`, frozen and balanced, with 4 figures per class and 1 photo each. Test figures prefer exactly identified figures. A missing test photo fails the run; nothing is silently dropped.

## How it got here (the tweaks, in order)

1. **First smoke:** 0.25 on 8 photos, too weak and too few to measure.
2. **Training data:** starter set plus open-licensed web photos (owner decision, 2026-12-12).
3. **Balanced test set v1:** 0.10. Mostly starter photos, learning rate 1e-4 (underfit), helmet-heavy.
4. **Four fixes (owner-approved, 2026-12-12):** learning rate 1e-3, balanced class weights, a mixed-source test set, validation by figure. Result: 0.40, then 0.50 after the review fixes.
5. **The final review found byte-identical duplicate images across training and test** (20 pairs). They are de-duplicated by content, and the test set was rebuilt. **The honest score is 0.35**; the earlier 0.50 was inflated by those duplicates.

## Limits

- 20 test photos: a one-photo change moves the score by 0.05.
- Droids are rarely recognised; their training photos are few, even with a weight of 3.2.
- Photos are of single figures on plain backgrounds. Piles, hands and busy backgrounds are not covered: no crop step (cropping did not help in testing).
- The model sorts into classes only. Exact identification (which minifigure) is a separate model.

## Reference: a general-purpose vision model

Owner decision, 2026-12-12: a zero-shot CLIP score (`openai/clip-vit-base-patch32`) on the same frozen test set is reported here **for reference only**. It never replaces or changes this model, and it is not part of the student workflow.

| Model | Balanced accuracy on the same 20 photos |
|---|---|
| This instructor model | 0.35 (7 of 20) |
| CLIP zero-shot (reference) | 0.50 (10 of 20): droids 0.00, helmets 0.75, jedi_sith 0.75, aliens 0.25, humans 0.75 |

From the `clip-reference` run on commit e856896 (GitHub Actions run 49816343137, artifact `clip_reference`; `INSTRUCTOR/clip_reference.py`, own requirements, CPU). It uses one prompt per class, written from the visual cue in the spec's class table and fixed before the run; it was never tuned on the test photos.

**Photo by photo:** both right on 4, both wrong on 7. Only this model was right on 3 photos, only CLIP on 6. An exact McNemar test on those 9 disagreements gives p ≈ 0.51: **with 20 test photos, the difference is not distinguishable from chance.**

**Both models fail on every droid** (0 of 4). As the owner decided, CLIP stays a reference: the camp keeps its own model, which students train and can inspect.

# Scalable Exercise Detection Taxonomy

This document records the intended direction for exercise detection, rep
counting, and future posture correction. It is meant to keep the dataset,
model labels, and app behavior aligned as the exercise catalog grows.

## Core Strategy

The app should stay selected-exercise first:

1. The user selects the exercise they want to perform.
2. The pose classifier predicts internal movement phases.
3. The app uses those phases to update reps and quality feedback.
4. The UI shows user-facing results, not raw classifier labels.

Raw labels such as `bodyweight_squat_bottom` or `pushup_top` are internal
implementation details. The user should see stable outputs like rep count,
current feedback, and later execution quality.

This approach is more reliable than global auto-detection for the first
versions because the model only needs to resolve states for the selected
exercise instead of choosing between every possible exercise in the catalog.

## Label Policy

Use one generic non-exercise class:

```text
rest
```

`rest` means the person is not currently performing the selected exercise, the
pose is unusable, or the frame is background/non-training movement.

Do not keep both `idle` and `standing_neutral` as global competing classes.
They overlap too much visually. A person standing still between squat reps can
look identical to a person standing idle, so the model cannot reliably infer
intent from posture alone.

Use exercise-specific phase labels instead:

```text
bodyweight_squat_top
bodyweight_squat_transition
bodyweight_squat_bottom

pushup_top
pushup_transition
pushup_bottom

plank_hold
```

For standing exercises, replace the generic `standing_neutral` concept with
the relevant top/start phase:

```text
squat_top
lunge_top
deadlift_top
shoulder_press_start
```

For the current dataset, the conceptual migration is:

```text
idle              -> rest
standing_neutral  -> bodyweight_squat_top, when used for squat reps
squat_down        -> bodyweight_squat_bottom
high_plank        -> pushup_top or plank_hold, depending on selected exercise
low_pushup        -> pushup_bottom
```

Most dynamic exercises should start with three phases:

```text
{exercise}_top
{exercise}_transition
{exercise}_bottom
```

Static exercises should use hold labels:

```text
plank_hold
side_plank_left_hold
side_plank_right_hold
wall_sit_hold
```

Micro-phases should not be the default. Add them only when a specific exercise
or coaching protocol needs more detail, such as tempo analysis, pauses,
lockout checks, sticking points, or physiotherapy checkpoints.

Possible future micro-phases:

```text
setup
eccentric_start
eccentric_mid
bottom_pause
concentric_mid
lockout
```

## Runtime Flow

The selected exercise should define which labels are valid at runtime.

Example for a squat:

```text
selected exercise: bodyweight_squat
valid labels:
  - bodyweight_squat_top
  - bodyweight_squat_transition
  - bodyweight_squat_bottom
  - rest
rep sequence:
  bodyweight_squat_top -> bodyweight_squat_bottom -> bodyweight_squat_top
```

Example for a pushup:

```text
selected exercise: pushup
valid labels:
  - pushup_top
  - pushup_transition
  - pushup_bottom
  - rest
rep sequence:
  pushup_top -> pushup_bottom -> pushup_top
```

After prediction, the app should filter or interpret probabilities through the
selected exercise metadata. This prevents unrelated labels from controlling
rep counting or feedback.

## Model Splitting Guidance

Do not split into squat, push, pull, hinge, and core models immediately.

Start with one on-device TFLite classifier plus metadata-based filtering by
selected exercise. This is simpler to ship and easier to test. It also avoids
early app complexity around loading multiple model files, routing exercises to
models, synchronizing label files, and managing model versions.

Family-specific models can be useful later, but they should be an optimization
driven by evidence.

Keep one global model while:

- the exercise catalog is small or medium sized
- latency is acceptable on target phones
- model size is acceptable
- selected-exercise filtering prevents most label confusion
- accuracy is good enough for rep counting and basic feedback

Consider splitting by movement family when one or more of these become real
problems:

- the global label count becomes hard to train accurately
- similar poses from unrelated exercises confuse each other
- model size or latency becomes too high on target phones
- one exercise family needs a different model architecture or input features
- updates need to ship independently by exercise family

Possible future model files:

```text
lower_body_classifier.tflite
push_classifier.tflite
pull_classifier.tflite
hinge_classifier.tflite
core_classifier.tflite
```

This is acceptable for phone deployment because TFLite models can be small, but
it adds operational complexity. Treat model splitting as a future capability,
not the first design.

## Exercise Metadata

The app should eventually have an exercise metadata layer instead of hard-coded
screen logic.

Each exercise should define:

- exercise id
- display name
- valid phase labels
- rep sequence
- required landmarks
- quality analyzer id

Example:

```text
id: bodyweight_squat
display name: Bodyweight Squat
valid labels:
  - bodyweight_squat_top
  - bodyweight_squat_transition
  - bodyweight_squat_bottom
  - rest
rep sequence:
  - bodyweight_squat_top
  - bodyweight_squat_bottom
  - bodyweight_squat_top
required landmarks:
  - hips
  - knees
  - ankles
quality analyzer: squat
```

## Analyzer Architecture

Posture correction should live in an analyzer layer, not directly in UI code.

Analyzer input:

- selected exercise
- pose landmarks
- current phase
- confidence
- recent phase history

Analyzer output:

- rep count updates
- current phase state
- feedback messages
- quality metrics

Useful quality metrics include:

- depth
- symmetry
- tempo
- range of motion
- lockout
- alignment
- stability

The first version of posture feedback should use landmark geometry and rules:
angles, distances, visibility, range of motion, and timing. This is still
scalable if the rules are organized as reusable analyzers per movement pattern
or exercise, rather than placed directly inside the UI.

Later, trained quality models can be added when enough coach-labeled or
physio-labeled examples exist. These models should augment or replace specific
rules only where rules are too crude.

## Initial Exercise Families

The first scalable catalog should focus on common bodyweight and gym movements.

Squat pattern:

- `bodyweight_squat_top`
- `bodyweight_squat_transition`
- `bodyweight_squat_bottom`
- future: goblet squat, back squat, leg press

Push pattern:

- `pushup_top`
- `pushup_transition`
- `pushup_bottom`
- future: bench press, shoulder press, dip

Pull pattern:

- future: pullup, lat pulldown, row

Hinge pattern:

- future: deadlift, Romanian deadlift, hip thrust

Lunge and single-leg pattern:

- future: lunge, split squat, step-up

Core and holds:

- `plank_hold`
- future: side plank, wall sit, dead bug, bird dog

## Acceptance Criteria For Future Changes

Any future taxonomy or model change should preserve these rules:

- The user-facing app does not expose raw classifier labels.
- `rest` is the only generic background/non-exercise label.
- Standing top/start positions are exercise-specific phases.
- Rep counting uses selected-exercise phase sequences.
- Quality feedback is produced by analyzers, not UI widgets.
- A single global model remains the default until metrics justify splitting.


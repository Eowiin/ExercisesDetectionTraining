import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

import '../models/exercise_definition.dart';

class ExerciseCatalog {
  static const restLabel = 'rest';

  static const supportedExercises = [
    ExerciseDefinition(
      id: 'bodyweight_squat',
      displayName: 'Bodyweight Squat',
      // Current deployed model labels. Future model labels should become:
      // bodyweight_squat_top, bodyweight_squat_transition, bodyweight_squat_bottom.
      phaseLabels: ['standing_neutral', 'squat_down'],
      topPhaseLabel: 'standing_neutral',
      bottomPhaseLabel: 'squat_down',
      requiredLandmarks: [
        PoseLandmarkType.leftHip,
        PoseLandmarkType.rightHip,
        PoseLandmarkType.leftKnee,
        PoseLandmarkType.rightKnee,
        PoseLandmarkType.leftAnkle,
        PoseLandmarkType.rightAnkle,
      ],
      qualityAnalyzerId: 'squat',
    ),
    ExerciseDefinition(
      id: 'pushup',
      displayName: 'Pushup',
      // Current deployed model labels. Future model labels should become:
      // pushup_top, pushup_transition, pushup_bottom.
      phaseLabels: ['high_plank', 'low_pushup'],
      topPhaseLabel: 'high_plank',
      bottomPhaseLabel: 'low_pushup',
      requiredLandmarks: [
        PoseLandmarkType.leftShoulder,
        PoseLandmarkType.rightShoulder,
        PoseLandmarkType.leftElbow,
        PoseLandmarkType.rightElbow,
        PoseLandmarkType.leftWrist,
        PoseLandmarkType.rightWrist,
      ],
      qualityAnalyzerId: 'pushup',
    ),
  ];

  static ExerciseDefinition? byId(String? id) {
    if (id == null) return null;
    for (final exercise in supportedExercises) {
      if (exercise.id == id) return exercise;
    }
    return null;
  }

  static String displayLabel(String label) {
    return switch (label) {
      'standing_neutral' => 'squat top',
      'squat_down' => 'squat bottom',
      'high_plank' => 'pushup top',
      'low_pushup' => 'pushup bottom',
      restLabel => 'rest',
      _ => label.replaceAll('_', ' '),
    };
  }
}

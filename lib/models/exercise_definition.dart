import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

class ExerciseDefinition {
  const ExerciseDefinition({
    required this.id,
    required this.displayName,
    required this.phaseLabels,
    required this.topPhaseLabel,
    required this.bottomPhaseLabel,
    required this.requiredLandmarks,
    required this.qualityAnalyzerId,
  });

  final String id;
  final String displayName;
  final List<String> phaseLabels;
  final String topPhaseLabel;
  final String bottomPhaseLabel;
  final List<PoseLandmarkType> requiredLandmarks;
  final String qualityAnalyzerId;

  bool acceptsLabel(String label) => phaseLabels.contains(label);
}

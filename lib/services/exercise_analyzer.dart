import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';

import '../models/exercise_definition.dart';

class ExerciseAnalysisResult {
  const ExerciseAnalysisResult({
    required this.repCount,
    required this.repPhase,
    this.feedback,
  });

  final int repCount;
  final String? repPhase;
  final String? feedback;
}

class ExerciseSessionAnalyzer {
  int _repCount = 0;
  String? _repPhase;

  int get repCount => _repCount;
  String? get repPhase => _repPhase;

  void reset() {
    _repCount = 0;
    _repPhase = null;
  }

  ExerciseAnalysisResult update({
    required ExerciseDefinition exercise,
    required String label,
    required double confidence,
    required Pose pose,
    required double confidenceThreshold,
  }) {
    String? feedback;

    if (confidence <= confidenceThreshold || !exercise.acceptsLabel(label)) {
      return ExerciseAnalysisResult(repCount: _repCount, repPhase: _repPhase);
    }

    if (label == exercise.bottomPhaseLabel && _repPhase != 'down') {
      _repPhase = 'down';
    } else if (label == exercise.topPhaseLabel && _repPhase == 'down') {
      _repPhase = 'up';
      _repCount++;
    }

    if (exercise.qualityAnalyzerId == 'squat' &&
        label == exercise.bottomPhaseLabel) {
      feedback = _checkSquatForm(pose);
    }

    return ExerciseAnalysisResult(
      repCount: _repCount,
      repPhase: _repPhase,
      feedback: feedback,
    );
  }

  String? _checkSquatForm(Pose pose) {
    final landmarks = pose.landmarks;
    final leftHip = landmarks[PoseLandmarkType.leftHip];
    final rightHip = landmarks[PoseLandmarkType.rightHip];
    final leftKnee = landmarks[PoseLandmarkType.leftKnee];
    final rightKnee = landmarks[PoseLandmarkType.rightKnee];

    if (leftHip == null ||
        rightHip == null ||
        leftKnee == null ||
        rightKnee == null) {
      return null;
    }

    final hipWidth = (leftHip.x - rightHip.x).abs();
    final kneeWidth = (leftKnee.x - rightKnee.x).abs();

    if (kneeWidth < hipWidth * 0.7) {
      return 'Push knees out';
    }
    return 'Good squat';
  }
}

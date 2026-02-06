import 'dart:math';

import 'package:flutter/services.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class PoseClassifier {
  Interpreter? _interpreter;
  List<String>? _labels;

  static const String modelFile = 'assets/fitness_classifier.tflite';
  static const String labelsFile = 'assets/labels.txt';

  Future<void> loadModel({void Function(String message)? log}) async {
    try {
      log?.call('Loading model: $modelFile');
      _interpreter = await Interpreter.fromAsset(
        modelFile,
        options: InterpreterOptions(),
      );
      final labelData = await rootBundle.loadString(labelsFile);
      _labels = labelData.split('\n').where((s) => s.isNotEmpty).toList();
      log?.call('Model loaded. Labels=${_labels!.length} $_labels');
    } catch (e) {
      log?.call('Error loading model: $e');
    }
  }

  List<String>? getLabels() {
    return _labels;
  }

  Map<String, double>? predict(Pose pose, {void Function(String message)? log}) {
    if (_interpreter == null || _labels == null) {
      log?.call('Predict called before model/labels ready.');
      return null;
    }

    final input = _normalizePose(pose);
    if (input.length != 66) {
      log?.call('Unexpected input length: ${input.length}');
    }

    final output = List.filled(
      _labels!.length,
      0.0,
    ).reshape([1, _labels!.length]);
    _interpreter!.run([input], output);

    final probabilities = List<double>.from(output[0]);

    final classification = <String, double>{};
    for (var i = 0; i < probabilities.length; i++) {
      if (i < _labels!.length) {
        classification[_labels![i]] = probabilities[i];
      }
    }
    return classification;
  }

  bool areLandmarksVisibleForExercise(
    Pose pose,
    String exercise, {
    void Function(String message)? log,
  }) {
    final requiredLandmarks = _getRequiredLandmarksForExercise(exercise);
    if (requiredLandmarks.isEmpty) return true;

    const visibilityThreshold = 0.85;

    for (final type in requiredLandmarks) {
      final landmark = pose.landmarks[type];
      if (landmark == null || landmark.likelihood < visibilityThreshold) {
        // For debugging, log all required landmark likelihoods when one fails.
        final likelihoods = requiredLandmarks.map((t) {
          final l = pose.landmarks[t];
          return '${t.name}: ${l?.likelihood.toStringAsFixed(2) ?? 'null'}';
        }).join(', ');
        log?.call(
          'Visibility check failed for $exercise. Threshold: $visibilityThreshold. Likelihoods: [$likelihoods]',
        );
        return false;
      }
    }
    return true;
  }

  List<PoseLandmarkType> _getRequiredLandmarksForExercise(String exercise) {
    switch (exercise) {
      case 'squat':
        return [
          PoseLandmarkType.leftHip,
          PoseLandmarkType.rightHip,
          PoseLandmarkType.leftKnee,
          PoseLandmarkType.rightKnee,
          PoseLandmarkType.leftAnkle,
          PoseLandmarkType.rightAnkle,
        ];
      case 'pushup':
        return [
          PoseLandmarkType.leftShoulder,
          PoseLandmarkType.rightShoulder,
          PoseLandmarkType.leftElbow,
          PoseLandmarkType.rightElbow,
          PoseLandmarkType.leftWrist,
          PoseLandmarkType.rightWrist,
        ];
      default:
        return [];
    }
  }

  List<double> _normalizePose(Pose pose) {
    final landmarks = pose.landmarks.values.toList()
      ..sort((a, b) => a.type.index.compareTo(b.type.index));

    final coords = <Point<double>>[];
    for (final landmark in landmarks) {
      coords.add(Point(landmark.x, landmark.y));
    }
    if (coords.length < 33) return List.filled(66, 0.0);

    final leftHip = coords[23];
    final rightHip = coords[24];
    final centerX = (leftHip.x + rightHip.x) / 2;
    final centerY = (leftHip.y + rightHip.y) / 2;

    final centered = <Point<double>>[];
    var maxDist = 0.0;
    for (final point in coords) {
      final nx = point.x - centerX;
      final ny = point.y - centerY;
      centered.add(Point(nx, ny));

      final dist = sqrt(nx * nx + ny * ny);
      if (dist > maxDist) maxDist = dist;
    }

    final flattened = <double>[];
    for (final point in centered) {
      if (maxDist > 0) {
        flattened.add(point.x / maxDist);
        flattened.add(point.y / maxDist);
      } else {
        flattened.add(0.0);
        flattened.add(0.0);
      }
    }
    return flattened;
  }

  void close() {
    _interpreter?.close();
  }
}

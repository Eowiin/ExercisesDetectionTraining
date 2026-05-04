import 'dart:io';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:google_mlkit_pose_detection/google_mlkit_pose_detection.dart';
import 'package:permission_handler/permission_handler.dart';

import '../services/pose_classifier.dart';
import '../services/exercise_analyzer.dart';
import '../services/exercise_catalog.dart';
import '../utils/image_utils.dart';
import '../utils/probability_smoother.dart';

class FitnessTrainerScreen extends StatefulWidget {
  const FitnessTrainerScreen({required this.cameras, super.key});

  final List<CameraDescription> cameras;

  @override
  State<FitnessTrainerScreen> createState() => _FitnessTrainerScreenState();
}

class _FitnessTrainerScreenState extends State<FitnessTrainerScreen> {
  CameraController? _controller;
  final PoseDetector _poseDetector = PoseDetector(
    options: PoseDetectorOptions(),
  );
  final PoseClassifier _classifier = PoseClassifier();
  final _smoother = MapProbabilitySmoother(windowSize: 10);
  final _exerciseAnalyzer = ExerciseSessionAnalyzer();
  static const _confidenceThreshold = 0.8;

  bool _isBusy = false;
  String _currentLabel = 'Waiting...';
  double _currentScore = 0.0;
  String? _feedback;
  List<String> _exerciseList = [];
  String? _selectedExerciseId;
  int _repCount = 0;

  int _frameCounter = 0;
  DateTime _lastLog = DateTime.fromMillisecondsSinceEpoch(0);

  @override
  void initState() {
    super.initState();
    _log('initState');
    _initializeCamera();
    _classifier.loadModel(log: _log).then((_) {
      if (!mounted) return;
      setState(() {
        _exerciseList = ExerciseCatalog.supportedExercises
            .map((exercise) => exercise.id)
            .toList();
      });
    });
  }

  Future<void> _initializeCamera() async {
    final cameraPermission = await Permission.camera.request();
    if (!cameraPermission.isGranted) {
      _log('Camera permission denied.');
      return;
    }

    final camera = widget.cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.front,
      orElse: () => widget.cameras.first,
    );
    _log('Using camera: ${camera.name} ${camera.lensDirection}');

    _controller = CameraController(
      camera,
      ResolutionPreset.medium,
      enableAudio: false,
      imageFormatGroup: Platform.isAndroid
          ? ImageFormatGroup.nv21
          : ImageFormatGroup.bgra8888,
    );

    await _controller!.initialize();
    if (!mounted) return;

    await _controller!.startImageStream(_processCameraImage);
    _log('Camera initialized. Image stream started.');
    setState(() {});
  }

  Future<void> _processCameraImage(CameraImage image) async {
    if (_isBusy) return;
    _isBusy = true;
    _frameCounter += 1;
    final now = DateTime.now();
    if (now.difference(_lastLog).inSeconds >= 2) {
      _lastLog = now;
      _log(
        'Frame $_frameCounter: ${image.width}x${image.height} format=${image.format.group}',
      );
    }

    try {
      final controller = _controller;
      if (controller == null) {
        _log('Controller is null. Skipping frame.');
        return;
      }

      final inputImage = ImageUtils.getInputImage(image, controller);
      final poses = await _poseDetector.processImage(inputImage);
      if (poses.isEmpty) {
        _log('No poses detected.');
      }

      if (poses.isNotEmpty) {
        final pose = poses.first;
        // Assumes predict() now returns a Map<String, double> of probabilities.

        final selectedExercise = ExerciseCatalog.byId(_selectedExerciseId);
        if (selectedExercise != null &&
            !_areLandmarksVisible(
              pose,
              selectedExercise.requiredLandmarks,
              selectedExercise.displayName,
            )) {
          if (mounted) {
            setState(() {
              _currentLabel = 'Please step back';
              _currentScore = 0.0;
              _feedback =
                  'Cannot see full body for ${selectedExercise.displayName}';
            });
          }
          _isBusy = false;
          return;
        }

        final classification = _classifier.predict(pose, log: _log);

        if (classification != null) {
          _smoother.add(classification);
          final smoothed = _smoother.smoothedProbabilities;

          // Find the label with the highest smoothed probability.
          String? topLabel;
          double topScore = 0.0;
          smoothed.forEach((label, score) {
            if (selectedExercise != null &&
                !selectedExercise.acceptsLabel(label) &&
                label != ExerciseCatalog.restLabel) {
              return;
            }
            if (score > topScore) {
              topScore = score;
              topLabel = label;
            }
          });

          _log('Smoothed Prediction: $topLabel score=$topScore');

          // --- State Update Logic ---
          var newLabel = _currentLabel;
          var newScore = _currentScore;
          var newRepCount = _repCount;
          String? newFeedback; // Start with null feedback for this frame

          if (selectedExercise != null) {
            // An exercise is selected, apply scoped labels and rep counting.
            final label = topLabel;
            if (label != null && topScore > _confidenceThreshold) {
              newLabel = label;
              newScore = topScore;

              final analysis = _exerciseAnalyzer.update(
                exercise: selectedExercise,
                label: label,
                confidence: topScore,
                pose: pose,
                confidenceThreshold: _confidenceThreshold,
              );
              newRepCount = analysis.repCount;
              newFeedback = analysis.feedback;
            }
            // If confidence is low, we don't update the label/score, so they keep their old values.
          } else {
            // No exercise selected, just show the best guess.
            newLabel = topLabel ?? 'Unknown';
            newScore = topScore;
          }

          if (mounted &&
              (newLabel != _currentLabel ||
                  newScore != _currentScore ||
                  newRepCount != _repCount ||
                  newFeedback != _feedback)) {
            setState(() {
              _currentLabel = newLabel;
              _currentScore = newScore;
              _repCount = newRepCount;
              _feedback = newFeedback;
            });
          }
        } else {
          _log('Prediction skipped (model not ready?).');
        }
      }
    } catch (e) {
      _log('Error processing frame: $e');
    } finally {
      _isBusy = false;
    }
  }

  Widget _buildExerciseSelector() {
    if (_exerciseList.isEmpty) {
      return const Text('Loading exercises...');
    }
    return DropdownButton<String>(
      value: _selectedExerciseId,
      hint: const Text(
        'Select Exercise',
        style: TextStyle(color: Colors.white),
      ),
      dropdownColor: Colors.black87,
      style: const TextStyle(color: Colors.white),
      isExpanded: true,
      items: _exerciseList.map((String value) {
        final exercise = ExerciseCatalog.byId(value);
        return DropdownMenuItem<String>(
          value: value,
          child: Text((exercise?.displayName ?? value).toUpperCase()),
        );
      }).toList(),
      onChanged: (String? newValue) {
        setState(() {
          _selectedExerciseId = newValue;
          _repCount = 0;
          _exerciseAnalyzer.reset();
          _smoother.clear();
          _currentLabel = 'Waiting...';
          _currentScore = 0.0;
          _feedback = null;
        });
      },
    );
  }

  bool _areLandmarksVisible(
    Pose pose,
    List<PoseLandmarkType> requiredLandmarks,
    String exerciseName,
  ) {
    if (requiredLandmarks.isEmpty) return true;

    const visibilityThreshold = 0.85;

    for (final type in requiredLandmarks) {
      final landmark = pose.landmarks[type];
      if (landmark == null || landmark.likelihood < visibilityThreshold) {
        final likelihoods = requiredLandmarks
            .map((t) {
              final landmark = pose.landmarks[t];
              return '${t.name}: ${landmark?.likelihood.toStringAsFixed(2) ?? 'null'}';
            })
            .join(', ');
        _log(
          'Visibility check failed for $exerciseName. Threshold: $visibilityThreshold. Likelihoods: [$likelihoods]',
        );
        return false;
      }
    }
    return true;
  }

  @override
  void dispose() {
    _controller?.dispose();
    _poseDetector.close();
    _classifier.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_controller == null || !_controller!.value.isInitialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    return Scaffold(
      appBar: AppBar(
        title: _buildExerciseSelector(),
        backgroundColor: Colors.black.withValues(alpha: 0.5),
      ),
      body: Stack(
        children: [
          CameraPreview(_controller!),
          Positioned(
            bottom: 50,
            left: 20,
            right: 20,
            child: Container(
              padding: const EdgeInsets.all(16),
              decoration: BoxDecoration(
                color: Colors.black.withValues(alpha: 0.7),
                borderRadius: BorderRadius.circular(16),
              ),
              child: Column(
                children: [
                  if (_selectedExerciseId != null)
                    Text(
                      'Reps: $_repCount',
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 32,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  if (_selectedExerciseId != null) const SizedBox(height: 8),
                  Text(
                    '${ExerciseCatalog.displayLabel(_currentLabel)} (${(_currentScore * 100).toStringAsFixed(1)}%)',
                    style: const TextStyle(
                      color: Colors.white,
                      fontSize: 24,
                      fontWeight: FontWeight.bold,
                    ),
                  ),
                  if (_feedback != null)
                    Text(
                      _feedback!,
                      style: TextStyle(
                        color: _feedback!.contains('Good')
                            ? Colors.green
                            : Colors.red,
                        fontSize: 20,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _log(String message) {
    if (kDebugMode) {
      debugPrint('[Fitness] $message');
    }
  }
}

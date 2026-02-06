import 'dart:collection';

/// A class to smooth a stream of probability maps using a sliding window
/// (Simple Moving Average).
class MapProbabilitySmoother {
  /// The number of recent values to include in the moving average.
  final int windowSize;

  final Queue<Map<String, double>> _window = Queue<Map<String, double>>();

  /// Creates a [MapProbabilitySmoother].
  ///
  /// [windowSize] determines how many of the latest probability maps
  /// are used to calculate the smoothed average. It must be greater than 0.
  MapProbabilitySmoother({this.windowSize = 10}) {
    if (windowSize <= 0) {
      throw ArgumentError('windowSize must be a positive integer.');
    }
  }

  /// Adds a new probability map to the window.
  void add(Map<String, double> probabilities) {
    // Remove the oldest value if the window is full.
    if (_window.length >= windowSize) {
      _window.removeFirst();
    }

    // Add the new value.
    _window.add(probabilities);
  }

  /// Returns the current smoothed probabilities.
  ///
  /// This is the average of the probabilities currently in the window for each class.
  /// Returns an empty map if no probabilities have been added.
  Map<String, double> get smoothedProbabilities {
    if (_window.isEmpty) {
      return {};
    }

    final sum = <String, double>{};

    // Sum probabilities for each class across all frames in the window.
    for (final frameProbs in _window) {
      frameProbs.forEach((label, probability) {
        sum[label] = (sum[label] ?? 0.0) + probability;
      });
    }

    final average = <String, double>{};
    sum.forEach((label, total) {
      average[label] = total / _window.length;
    });

    return average;
  }

  /// Clears all probabilities from the window.
  void clear() {
    _window.clear();
  }
}
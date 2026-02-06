import 'package:camera/camera.dart';
import 'package:flutter/material.dart';

import 'screens/fitness_trainer_screen.dart';

class MyApp extends StatelessWidget {
  const MyApp({required this.cameras, super.key});

  final List<CameraDescription> cameras;

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      theme: ThemeData.dark(),
      debugShowCheckedModeBanner: false,
      home: FitnessTrainerScreen(cameras: cameras),
    );
  }
}

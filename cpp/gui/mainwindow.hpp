#pragma once
#include <QMainWindow>
#include <array>
#include <random>

#include "enn/model.hpp"

class QCheckBox;
class QComboBox;
class QLabel;
class QProgressBar;
class QSlider;
class SignalPlot;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);

private slots:
    void generateSignal();   // new random window of the selected class -> classify
    void classify();         // run the current window through FP32 or INT8 model
    void loadModel();        // pick another .enn file

private:
    bool loadModelFrom(const QString& path);

    enn::Model fp32_, int8_;
    bool modelReady_ = false;
    std::mt19937 rng_{2027};
    enn::Tensor current_;

    QComboBox* classBox_ = nullptr;
    QSlider* noiseSlider_ = nullptr;
    QLabel* noiseLabel_ = nullptr;
    QCheckBox* int8Box_ = nullptr;
    SignalPlot* plot_ = nullptr;
    std::array<QProgressBar*, 4> bars_{};
    QLabel* resultLabel_ = nullptr;
    QLabel* latencyLabel_ = nullptr;
    QLabel* modelLabel_ = nullptr;
};

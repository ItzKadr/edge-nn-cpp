#include "mainwindow.hpp"

#include <QCheckBox>
#include <QComboBox>
#include <QFileDialog>
#include <QFileInfo>
#include <QGridLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QMessageBox>
#include <QProgressBar>
#include <QPushButton>
#include <QSlider>
#include <QStatusBar>
#include <QVBoxLayout>
#include <chrono>
#include <exception>

#include "enn/quant.hpp"
#include "enn/signal.hpp"
#include "signalplot.hpp"

#include <QCoreApplication>
#include <QDir>

namespace {

// Where is artifacts/model.enn? CMake bakes the path in (ENN_ARTIFACTS_DIR); the qmake build
// cannot (spaces in paths break -D on the command line), so we also search next to the exe.
QString findArtifactsDir() {
    QStringList candidates;
    const QString env = qEnvironmentVariable("ENN_ARTIFACTS");
    if (!env.isEmpty()) candidates << env;
#ifdef ENN_ARTIFACTS_DIR
    candidates << QString(ENN_ARTIFACTS_DIR);
#endif
    const QString exeDir = QCoreApplication::applicationDirPath();
    for (const char* rel : {"artifacts", "../artifacts", "../../artifacts", "../../../artifacts"})
        candidates << QDir(exeDir).filePath(rel);
    for (const QString& dir : candidates)
        if (QFileInfo::exists(dir + "/model.enn")) return QDir::cleanPath(dir);
    return exeDir;
}

}  // namespace

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle("Edge NN: vibration fault classifier (C++17 engine)");

    auto* central = new QWidget(this);
    auto* root = new QVBoxLayout(central);

    // --- controls ---
    auto* controls = new QHBoxLayout;
    classBox_ = new QComboBox;
    for (const auto& name : enn::kClassNames) classBox_->addItem(QString::fromStdString(name));
    noiseSlider_ = new QSlider(Qt::Horizontal);
    noiseSlider_->setRange(0, 200);   // noise std 0.00 .. 2.00 (training range is 0.30 .. 1.00)
    noiseSlider_->setValue(60);
    noiseLabel_ = new QLabel;
    int8Box_ = new QCheckBox("INT8 engine");
    auto* genBtn = new QPushButton("Generate signal");
    auto* loadBtn = new QPushButton("Load model...");
    controls->addWidget(new QLabel("Machine state:"));
    controls->addWidget(classBox_);
    controls->addWidget(new QLabel("Noise:"));
    controls->addWidget(noiseSlider_, 1);
    controls->addWidget(noiseLabel_);
    controls->addWidget(int8Box_);
    controls->addWidget(genBtn);
    controls->addWidget(loadBtn);
    root->addLayout(controls);

    // --- plot ---
    plot_ = new SignalPlot;
    root->addWidget(plot_, 1);

    // --- probabilities ---
    auto* probBox = new QGroupBox("Model output (softmax)");
    auto* grid = new QGridLayout(probBox);
    for (std::size_t i = 0; i < bars_.size(); ++i) {
        bars_[i] = new QProgressBar;
        bars_[i]->setRange(0, 1000);
        bars_[i]->setFormat("%p%");
        grid->addWidget(new QLabel(QString::fromStdString(enn::kClassNames[i])), static_cast<int>(i), 0);
        grid->addWidget(bars_[i], static_cast<int>(i), 1);
    }
    root->addWidget(probBox);

    resultLabel_ = new QLabel;
    resultLabel_->setStyleSheet("font-size: 15px; font-weight: 600;");
    latencyLabel_ = new QLabel;
    root->addWidget(resultLabel_);
    root->addWidget(latencyLabel_);
    modelLabel_ = new QLabel;
    statusBar()->addWidget(modelLabel_);
    setCentralWidget(central);
    resize(900, 620);

    connect(genBtn, &QPushButton::clicked, this, &MainWindow::generateSignal);
    connect(loadBtn, &QPushButton::clicked, this, &MainWindow::loadModel);
    connect(classBox_, &QComboBox::currentIndexChanged, this, &MainWindow::generateSignal);
    connect(noiseSlider_, &QSlider::valueChanged, this, &MainWindow::generateSignal);
    connect(int8Box_, &QCheckBox::toggled, this, &MainWindow::classify);

    loadModelFrom(findArtifactsDir() + "/model.enn");
    generateSignal();
}

bool MainWindow::loadModelFrom(const QString& path) {
    try {
        enn::Model m = enn::Model::load(path.toStdString());
        std::mt19937 calibRng(7);
        std::vector<enn::Tensor> calib;
        for (int i = 0; i < 200; ++i) calib.push_back(enn::make_signal(i % 4, calibRng));
        int8_ = enn::quantize_int8(m, calib);
        fp32_ = std::move(m);
        modelReady_ = true;
        modelLabel_->setText(QString("Model: %1  |  %2 params  |  FP32 %3 B, INT8 %4 B")
                                 .arg(QFileInfo(path).fileName())
                                 .arg(fp32_.num_params())
                                 .arg(fp32_.size_bytes())
                                 .arg(int8_.size_bytes()));
        return true;
    } catch (const std::exception& e) {
        modelReady_ = false;
        modelLabel_->setText("No model loaded");
        QMessageBox::warning(this, "Cannot load model",
                             QString("%1\n\nRun `python train.py` first, or use \"Load model...\".").arg(e.what()));
        return false;
    }
}

void MainWindow::loadModel() {
    const QString path = QFileDialog::getOpenFileName(this, "Open .enn model", findArtifactsDir(), "ENN model (*.enn)");
    if (!path.isEmpty() && loadModelFrom(path)) classify();
}

void MainWindow::generateSignal() {
    const float noise = static_cast<float>(noiseSlider_->value()) / 100.0f;
    noiseLabel_->setText(QString::number(noise, 'f', 2));
    current_ = enn::make_signal(classBox_->currentIndex(), rng_, noise);
    plot_->setSignal(current_.data, enn::kSampleRate);
    classify();
}

void MainWindow::classify() {
    if (!modelReady_ || current_.size() == 0) return;
    const enn::Model& m = int8Box_->isChecked() ? int8_ : fp32_;

    // Average over many runs: a single ~100 us call is below timer resolution noise.
    constexpr int kRuns = 200;
    const auto t0 = std::chrono::steady_clock::now();
    enn::Prediction pred;
    for (int i = 0; i < kRuns; ++i) pred = m.predict(current_);
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kRuns;

    for (std::size_t i = 0; i < bars_.size(); ++i) bars_[i]->setValue(static_cast<int>(pred.probs[i] * 1000.0f));
    const bool correct = pred.label == classBox_->currentIndex();
    resultLabel_->setText(QString("Predicted: %1   (%2)")
                              .arg(QString::fromStdString(enn::kClassNames[static_cast<std::size_t>(pred.label)]))
                              .arg(correct ? "correct" : "WRONG"));
    resultLabel_->setStyleSheet(QString("font-size: 15px; font-weight: 600; color: %1;")
                                    .arg(correct ? "#1a7f37" : "#cf222e"));
    latencyLabel_->setText(QString("%1 inference: %2 us per window (single thread, mean of %3 runs)")
                               .arg(int8Box_->isChecked() ? "INT8" : "FP32")
                               .arg(us, 0, 'f', 1)
                               .arg(kRuns));
}

#pragma once
// Lightweight oscilloscope-style plot drawn with QPainter (no Qt Charts dependency,
// which matters on embedded Qt builds where Charts is often not shipped).
#include <QWidget>
#include <vector>

class SignalPlot : public QWidget {
    Q_OBJECT
public:
    explicit SignalPlot(QWidget* parent = nullptr);
    void setSignal(std::vector<float> samples, double sampleRate);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    std::vector<float> samples_;
    double sampleRate_ = 1.0;
};

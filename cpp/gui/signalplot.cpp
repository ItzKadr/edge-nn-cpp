#include "signalplot.hpp"

#include <QPainter>
#include <QPainterPath>
#include <algorithm>
#include <cmath>

SignalPlot::SignalPlot(QWidget* parent) : QWidget(parent) {
    setMinimumSize(520, 220);
    setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
}

void SignalPlot::setSignal(std::vector<float> samples, double sampleRate) {
    samples_ = std::move(samples);
    sampleRate_ = sampleRate;
    update();   // schedule a repaint
}

void SignalPlot::paintEvent(QPaintEvent*) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    const QPalette& pal = palette();
    p.fillRect(rect(), pal.base());

    const int left = 48, right = 12, top = 12, bottom = 28;
    const QRectF area(left, top, width() - left - right, height() - top - bottom);

    // fixed y-range so that noise and amplitude changes are visible between signals
    float ymax = 4.0f;
    for (float v : samples_) ymax = std::max(ymax, std::fabs(v));
    ymax = std::ceil(ymax);

    p.setPen(QPen(pal.color(QPalette::Mid), 1, Qt::DashLine));
    for (int k = -2; k <= 2; ++k) {
        const double y = area.center().y() - k * area.height() / 4.0;
        p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
        p.setPen(pal.color(QPalette::Text));
        p.drawText(QRectF(0, y - 8, left - 6, 16), Qt::AlignRight | Qt::AlignVCenter,
                   QString::number(static_cast<double>(ymax) * k / 2.0, 'g', 2));
        p.setPen(QPen(pal.color(QPalette::Mid), 1, Qt::DashLine));
    }
    p.setPen(pal.color(QPalette::Text));
    const double seconds = samples_.empty() ? 0.0 : static_cast<double>(samples_.size()) / sampleRate_;
    p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 20), Qt::AlignLeft, "0 s");
    p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 20), Qt::AlignRight,
               QString::number(seconds, 'f', 2) + " s");
    p.drawText(QRectF(area.left(), area.bottom() + 4, area.width(), 20), Qt::AlignHCenter, "vibration, g");

    if (samples_.size() < 2) return;
    QPainterPath path;
    for (std::size_t i = 0; i < samples_.size(); ++i) {
        const double x = area.left() + area.width() * static_cast<double>(i) / static_cast<double>(samples_.size() - 1);
        const double y = area.center().y() - (samples_[i] / ymax) * area.height() / 2.0;
        if (i == 0) path.moveTo(x, y);
        else path.lineTo(x, y);
    }
    p.setPen(QPen(pal.color(QPalette::Highlight), 1.6));
    p.drawPath(path);
}

#include <QApplication>
#include <QPixmap>
#include <QTimer>

#include "mainwindow.hpp"

// enn_gui                         -> interactive demo
// enn_gui --screenshot out.png    -> render the window once, save it, exit (used for the README)
int main(int argc, char** argv) {
    QApplication app(argc, argv);
    MainWindow w;
    w.show();

    const QStringList args = app.arguments();
    const int i = static_cast<int>(args.indexOf("--screenshot"));
    if (i >= 0 && i + 1 < args.size()) {
        const QString path = args.at(i + 1);
        QTimer::singleShot(600, &w, [&w, path] {
            w.grab().save(path);
            QApplication::quit();
        });
    }
    return app.exec();
}

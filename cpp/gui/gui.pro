# QMake build of the Qt demo (the CMake build in ../CMakeLists.txt builds the same app).
#   qmake gui.pro && mingw32-make        (or: make / nmake, depending on the kit)
QT += widgets
CONFIG += c++17 release
TARGET = enn_gui

INCLUDEPATH += ../include
# artifacts/ is found at run time next to the executable (see findArtifactsDir in mainwindow.cpp)

SOURCES += \
    main.cpp \
    mainwindow.cpp \
    signalplot.cpp \
    ../src/layers.cpp \
    ../src/model.cpp \
    ../src/quant.cpp \
    ../src/io.cpp \
    ../src/signal.cpp

HEADERS += \
    mainwindow.hpp \
    signalplot.hpp

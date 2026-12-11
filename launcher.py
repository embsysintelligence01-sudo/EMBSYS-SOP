#!/usr/bin/env python3
import sys
from pathlib import Path


def main():
    if '--headless-purity' in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent/'engines'/'Jeweltracker'))
        from engines.purity.headless import main as purity_main
        return purity_main([item for item in sys.argv[1:] if item != '--headless-purity'])
    from PyQt5 import QtWidgets
    from app.main_window import MainWindow

    application = QtWidgets.QApplication(sys.argv[:1])
    application.setApplicationName('EMBSYS SOP')
    window = MainWindow()
    window.show()
    if '--smoke-ui' in sys.argv:
        application.processEvents()
        window.close()
        return 0
    return application.exec_()


if __name__ == '__main__':
    sys.exit(main())

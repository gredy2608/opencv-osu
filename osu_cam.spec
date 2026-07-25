# PyInstaller spec for OsuCam — builds a single-file executable.
# Windows: pyinstaller osu_cam.spec  ->  dist/OsuCam.exe
# macOS:   pyinstaller osu_cam.spec  ->  dist/OsuCam and dist/OsuCam.app
import sys

from PyInstaller.utils.hooks import collect_data_files

# mediapipe ships graph/model data files that must travel with the app
datas = collect_data_files("mediapipe")
datas.append(("hand_landmarker.task", "."))
datas.append(("pose_landmarker_lite.task", "."))

a = Analysis(
    ["osu_cam.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    # NOTE: matplotlib cannot be excluded — mediapipe imports it at load time
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="OsuCam",
    debug=False,
    strip=False,
    upx=False,
    console=True,  # keep a console so download/camera errors are visible
    icon=None,
)

if sys.platform == "darwin":
    app = BUNDLE(
        exe,
        name="OsuCam.app",
        icon=None,
        bundle_identifier="com.osucam.game",
        info_plist={
            "NSCameraUsageDescription":
                "OsuCam uses the camera to track your hands so you can hit the circles.",
            "NSHighResolutionCapable": True,
        },
    )

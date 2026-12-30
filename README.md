<p align="center">
  <img src="Images/logo.png" alt="drawing" width="700"/>
</p>

#

QuantUS is an open-source quantitative analysis tool designed for ultrasonic tissue characterization and contrast enhanced imaging analysis. This software provides an ultrasound system-independent platform for standardized, interactive, and scalable quantitative ultrasound research. QuantUS follows a two-tier architecture that separates core functionality in its backend engines from user interaction support in the frontend. The software is compatible on Mac OS X, Windows, and Linux.

Currently developed backends support quantitative ultrasound (QUS) backscatter analysis and dynamic contrast-enhanced ultrasound (CEUS) perfusion imaging analysis in both 2D and 3D. However, the plugin-based architecture allows for easy extension to additional QUS methods and analysis types in the future.

Note that the GUI in this repository is incomplete. Specifically, the CEUS GUI only supports manual segmentation (i.e. no viewing of pre-existing segmentations, no analysis, no visualizations). Please refer to the legacy version of the QuantUS GUI for more complete frontend support. More information about each backend can be found in their respective repositories. Also, support for batch processing is exclusively supported in the backend repositories at this time.

## Installation

To clone this repository, run

```shell
git clone --recurse-submodules https://github.com/QuantUS-OpenSource/QuantUS.git
```

To set up the Python virtual environment and install dependencies to run QuantUS, run the following commands. Let `PYTHON311` be the path to your Python3.11 interpreter. Note that if you are using Windows, the pyradiomics install below may fail without an additional installation (more on this below).

```shell
cd QuantUS
$PYTHON311 -m pip install virtualenv
$PYTHON311 -m virtualenv .venv
source .venv/bin/activate                           # Unix
.venv\Scripts\activate                              # Windows (cmd)
pip install --upgrade pip setuptools wheel
pip install numpy
pip install -r requirements.txt
pip install -r engines/qus/requirements.txt
pip install pyradiomics==3.0.1 --no-build-isolation
./saveQt.sh                                         # Unix
.\saveQt.ps1                                        # Windows (PowerShell)
```

To run the GUI, use

```shell
source .venv/bin/activate                           # Unix
.venv\Scripts\activate                              # Windows (cmd)
python qus_gui.py                                   # Run QUS GUI
python ceus_gui.py                                  # Run CEUS GUI
```

### Note for Windows users

If you encounter an error during the pyradiomics install above, you will need to first install Microsoft C++ Build Tools, which can be found here: https://visualstudio.microsoft.com/visual-cpp-build-tools/

### Keeping your version up to date

To keep your local copy of all QuantUS backends up to date, run the following commands from the root `QuantUS` directory to update all backends to their latest versions:

```shell
git submodule update --remote --merge
```

Note that this moves the backends to their latest commits, which may be newer than the versions this frontend was tested with. To return to the tested versions, run `git submodule update --init`.

## Building a downloadable app (QUS)

The QUS GUI can be packaged as a standalone application that runs without Python or a terminal: `QuantUS.app` (and optionally a `.dmg` installer) on macOS, or a folder containing `QuantUS.exe` on Windows. Builds use [PyInstaller](https://pyinstaller.org) and must be made on the operating system you are building for.

**Requirements:** Python 3.11 from [python.org](https://www.python.org/downloads/), this repository cloned with `--recurse-submodules`, and on macOS the Xcode command line tools (`xcode-select --install`). You do not need to set up `.venv` first. The build scripts create their own environment in `.build_venv`.

**macOS**

```shell
./build_qus.sh          # creates dist/QuantUS.app
./build_qus.sh --dmg    # also creates installer_output/QuantUS-0.1.0-mac.dmg
```

**Windows (PowerShell)**

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\build_qus.ps1 -PythonPath (py -3.11 -c "import sys; print(sys.executable)")   # creates dist\QuantUS\QuantUS.exe
```

The scripts install all dependencies, compile the Qt `.ui` files, and run PyInstaller. A build can take anywhere from 15 minutes to over an hour. 

**Sharing the app:** distribute the whole `dist/QuantUS.app` (macOS) or the whole `dist\QuantUS` folder (Windows, e.g. zipped), not only the executable. The builds are unsigned, so on first launch macOS users right-click the app and choose **Open**, and Windows users click **More info → Run anyway**.

**Logs:** the packaged app has no console window. Its output and errors are written to:

- macOS: `~/Library/Application Support/QuantUS/quantus.log`
- Windows: `%LOCALAPPDATA%\QuantUS\quantus.log`

**Plugins:** in the packaged app, external plugins go in the user's application data folder instead of the repository:

- macOS: `~/Library/Application Support/QuantUS/plugins/`
- Windows: `%LOCALAPPDATA%\QuantUS\plugins\`

This folder is created on first launch, with a subfolder for each plugin type and a `README.txt`:

```
plugins/
├─ image_loading/<name>/main.py                      scan loaders (must define EntryClass)
├─ seg_loading/<file>.py                             segmentation loaders
├─ analysis_config/<file>.py                         analysis config loaders
├─ analysis/<type>/analysis_methods/<file>.py        analysis methods (types: paramap, bmode)
├─ analysis/<type>/analysis_aggregators/<file>.py
├─ visualizations/<type>/visualization_funcs/<file>.py
└─ data_export/<type>/export_funcs/<file>.py
```

External plugins must import QuantUS code with absolute imports (e.g. `from quantus.data_objs.image import UltrasoundRfImage`); relative imports such as `from ....data_objs` only work for built-in plugins. Plugins can only use Python libraries bundled with the app. Restart QuantUS after adding a plugin. You can choose a different folder by setting the `QUANTUS_PLUGIN_DIR` environment variable.


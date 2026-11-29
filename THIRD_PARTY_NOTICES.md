# Third-Party Software Notices and Licenses

This project (**Surveillance AI Monitor**) is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**.  
See the accompanying `LICENSE` file for the full AGPL-3.0 license text.

---

## 1. Components Bundled in the Windows Launcher Binary Distribution (`SurveillanceAIMonitor-*-win64.zip`)

The prebuilt Windows launcher package includes the following third-party open-source runtime components:

### Python 3.12 (`python312.dll` and Python Standard Library)
- **License**: Python Software Foundation License Version 2 (PSF-2.0)
- **Copyright**: Copyright (c) 2001-2026 Python Software Foundation. All rights reserved.
- **License URL**: https://docs.python.org/3/license.html

### OpenSSL 3.x (`libcrypto-3.dll`, `libssl-3.dll`)
- **License**: Apache License 2.0
- **Copyright**: Copyright (c) The OpenSSL Project Authors. All rights reserved.
- **License URL**: https://www.openssl.org/source/license.html

### Tcl / Tk (`tcl86t.dll`, `tk86t.dll`)
- **License**: Tcl/Tk License (BSD-style permissive license)
- **Copyright**: Copyright (c) Regents of the University of California, Sun Microsystems, Inc., Scriptics Corporation, ActiveState Corporation, and other parties.
- **License URL**: https://www.tcl-lang.org/software/tcltk/license.html

### libffi (`libffi-8.dll`)
- **License**: MIT License
- **Copyright**: Copyright (c) 1996-2024 Anthony Green, Red Hat, Inc. and others.
- **License URL**: https://github.com/libffi/libffi/blob/master/LICENSE

### zlib (`zlib1.dll`)
- **License**: zlib License
- **Copyright**: Copyright (c) 1995-2024 Jean-loup Gailly and Mark Adler.
- **License URL**: https://zlib.net/zlib_license.html

### PyInstaller Bootloader (`SurveillanceAIMonitor.exe`)
- **License**: GNU General Public License v2 or later with the PyInstaller Bootloader Exception (which explicitly permits distributing compiled applications using the unmodified bootloader under any compatible license).
- **Copyright**: Copyright (c) PyInstaller Development Team.
- **License URL**: https://github.com/pyinstaller/pyinstaller/blob/develop/COPYING.txt

### Microsoft Visual C++ Runtime (`VCRUNTIME140.dll`, `VCRUNTIME140_1.dll`)
- Standard Windows system / Python for Windows redistributable runtime libraries.

---

## 2. Components Downloaded On-Demand by the User (Not Bundled in Release ZIP)

When the user runs the first-time setup wizard, `setup_windows.bat`, or clicks an on-demand backend install button inside the application, the following packages are downloaded directly from their official upstream repositories onto the user's machine and are governed by their respective licenses:

| Package / Tool | License | Upstream Source |
| :--- | :--- | :--- |
| **Ultralytics (`ultralytics`, YOLO26)** | **AGPL-3.0** (or Ultralytics Enterprise License) | https://github.com/ultralytics/ultralytics |
| **OpenVINO (`openvino`)** | **Apache-2.0** | https://github.com/openvinotoolkit/openvino |
| **PyTorch (`torch`, `torchvision`)** | **BSD-3-Clause** *(Optional NVIDIA CUDA binaries downloaded from PyTorch's official `cu132`/`cu130`/`cu128` index are subject to the NVIDIA CUDA EULA)* | https://github.com/pytorch/pytorch |
| **OpenCV (`opencv-python`)** | **Apache-2.0** | https://github.com/opencv/opencv-python |
| **CustomTkinter (`customtkinter`)** | **MIT / CC0-1.0** | https://github.com/TomSchimansky/CustomTkinter |
| **Pillow (`pillow`)** | **MIT-CMU** | https://github.com/python-pillow/Pillow |
| **psutil (`psutil`)** | **BSD-3-Clause** | https://github.com/giampaolo/psutil |
| **Requests (`requests`)** | **Apache-2.0** | https://github.com/psf/requests |
| **NumPy (`numpy`)** | **BSD-3-Clause** | https://github.com/numpy/numpy |
| **uv (Astral installer, downloaded on first run)** | **MIT / Apache-2.0** | https://github.com/astral-sh/uv |

---

## 3. External Software (Not Bundled / Separate Process)

- **LM Studio** & user-loaded local VLM models (e.g., Gemma 4): Communicated with strictly over local HTTP API (`http://localhost:1234`) as an independent user-installed application. Users must comply with LM Studio's Terms of Service and each model's respective license.

# Third-party notices

No third-party source is copied into this repository. The packages below are
installed from PyPI when you install Page Turner. Versions are what
`pip install -e ".[dev]"` resolved on 16 December 2026 with Python 3.12 on
Linux, from the ranges in `pyproject.toml`. They are not pinned.

Page Turner's own code calls PyMuPDF to open, render, and write PDFs. It calls
OpenCV, NumPy, and SciPy for image measurements. It calls Flask for the local
web app. It does not call PyMuPDF's layout analysis or the ONNX models that
ship inside PyMuPDF 2.2.

## Vendored or copied code

None. Nothing in this repository is copied or adapted from another project's
source. The synthetic exercises in `tests/synthetic/` were written for Page
Turner and are marked CC0 in `tests/synthetic/README.md`.

## Direct runtime dependencies

| Package | Version | Licence | Copyleft |
| --- | --- | --- | --- |
| [PyMuPDF](https://github.com/pymupdf/PyMuPDF) (`pymupdf`) | 2.2 | GNU AGPL-3.0 **or** an Artifex commercial licence | **Yes. Strong copyleft.** |
| [opencv-python-headless](https://github.com/opencv/opencv-python) | 5.1.0.95 | Apache-2.0 for the OpenCV library; MIT for the packaging scripts. The wheel also bundles FFmpeg under LGPL-2.1 | **Yes. Weak copyleft, in the bundled FFmpeg libraries.** |
| [NumPy](https://numpy.org) | 2.5.5 | BSD-3-Clause, plus bundled components under 0BSD, MIT, Zlib, and CC0-1.0 | No |
| [SciPy](https://scipy.org) | 1.18.1 | BSD-3-Clause. Bundled Qhull keeps its own notice-preserving licence, which is not copyleft | No |
| [Flask](https://flask.palletsprojects.com) | 3.1.3 | BSD-3-Clause | No |

### PyMuPDF is AGPL-3.0 or commercial

Verified from the installed wheel, not from memory:

- `pymupdf-2.2.dist-info/COPYING` says `Dual Licensed - GNU AFFERO GPL 3.0 or Artifex Commercial License`.
- `pymupdf-2.2.dist-info/licenses/GNU_AFFERO_GPL_3.0.txt` is the GNU Affero General Public License, version 3.
- PyPI metadata for 2.2 uses the same dual-licence line: https://pypi.org/project/pymupdf/2.2/
- Artifex states the same choice at https://pymupdf.io/licensing

PyMuPDF 1.28.2, the last 1.x release, uses that same dual licence and has no
extra Python dependencies. PyMuPDF 2.2 adds the dependencies in the next
table, including ONNX Runtime and the model files below. `requires-python` on
this project is `pymupdf>=1.24`, so a new install currently receives 2.2.

One file inside the wheel does not match that statement. `pymupdf/__init__.py`
begins with `SPDX-License-Identifier: GPL-3.0-only`. GPL-3.0-only is also
copyleft, and it is not the same licence as AGPL-3.0. The package `COPYING`
file and the PyPI licence field both say AGPL-3.0 or commercial. That header
disagreement is unresolved here.

The wheel contains pretrained weights and no separate weight licence:

- `pymupdf/layout/resources/onnx/*.onnx` (layout and table models)
- `pymupdf4llm/ocr/ocr_decision_model.onnx`

Those files are members of the `pymupdf` 2.2 wheel, so they travel under the
package licence above. `pymupdf-layout` 2.2 and `pymupdf4llm` 2.2 are empty
placeholder packages whose metadata names no licence of their own. Their
metadata says the code now lives in `pymupdf`.

### FFmpeg LGPL-2.1 is bundled in the OpenCV wheel

The OpenCV library in this wheel is Apache-2.0 (`cv2/LICENSE-3RD-PARTY.txt`).
The packaging scripts are MIT (`cv2/LICENSE.txt`, copyright Olli-Pekka
Heinisuo). PyPI's classifier is Apache-2.0.

The same notice file says: "FFmpeg is redistributed within all opencv-python
packages" and then prints the GNU Lesser General Public License, version 2.1.
The Linux x86_64 wheel installed here contains `libavcodec`, `libavformat`,
`libavutil`, `libswresample`, and `libswscale`. It does not contain Qt.
The notice says Qt 5 (LGPL-3.0) is shipped only in non-headless Linux and
macOS wheels, and that macOS wheels also ship further LGPL libraries
(libbluray, GnuTLS, Nettle, Hogweed, libintl, LAME, libp11, librtmp, libsoxr,
and libtasn1). Those macOS binaries were not installed here. The statement
comes from the notice file inside the Linux wheel.

The same Linux wheel also contains `libgfortran`, `libquadmath`, and
OpenBLAS (`libopenblasp`). OpenBLAS identifies itself in the binary. The
notice file does not name `libgfortran` or `libquadmath`, and those binaries
do not carry a licence string, so their exact terms are not confirmed here.
They are the usual GCC runtime companions of an OpenBLAS build.

Other bundled libraries that the notice does name (libpng, libvpx, libavif,
and others) are permissive. They are not flagged.

## Transitive runtime dependencies

These are installed because a direct dependency requires them.

| Package | Version | Required by | Licence | Copyleft |
| --- | --- | --- | --- | --- |
| blinker | 1.9.0 | Flask | MIT | No |
| click | 8.5.1 | Flask | BSD-3-Clause | No |
| itsdangerous | 2.2.0 | Flask | BSD-3-Clause | No |
| Jinja2 | 3.1.6 | Flask | BSD-3-Clause | No |
| MarkupSafe | 3.0.4 | Flask | BSD-3-Clause | No |
| Werkzeug | 3.1.9 | Flask | BSD-3-Clause | No |
| networkx | 3.7 | PyMuPDF 2.2 | BSD-3-Clause | No |
| PyYAML | 6.0.5 | PyMuPDF 2.2 | MIT | No |
| psutil | 7.2.2 | PyMuPDF 2.2 | BSD-3-Clause | No |
| tabulate | 0.10.0 | PyMuPDF 2.2 | MIT | No |
| pymupdf-layout | 2.2 | PyMuPDF 2.2 | No licence metadata. Empty placeholder. The layout code is inside `pymupdf` | Covered by PyMuPDF |
| pymupdf4llm | 2.2 | PyMuPDF 2.2 | No licence metadata. Empty placeholder. The code is inside `pymupdf` | Covered by PyMuPDF |
| onnxruntime | 1.32.0 | PyMuPDF 2.2 | MIT | See Eigen below |
| protobuf | 7.37.0 | onnxruntime | BSD-3-Clause | No |
| flatbuffers | 26.12.11 | onnxruntime | Apache-2.0 | No |

ONNX Runtime's own licence is MIT. Its `ThirdPartyNotices.txt` includes Eigen
under the Mozilla Public License 2.0. MPL-2.0 is file-level copyleft: changes
to those files stay under MPL, and it does not relicense the rest of a
program. The same notice says this build of Mbed TLS is used under
Apache-2.0 (Mbed TLS is dual Apache-2.0 or GPL-2.0-or-later). Other mentions
of the GPL in that file are the MPL definition of a "secondary licence" and a
sentence about debugging LGPL libraries. They are not a separate AGPL
component.

## Test-only dependencies

Installed by the `dev` extra. Not imported by the app.

| Package | Version | Licence |
| --- | --- | --- |
| pytest | 9.2.0 | MIT |
| pluggy | 1.7.0 | MIT |
| iniconfig | 2.3.1 | MIT |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| Pygments | 2.21.0 | BSD-2-Clause |

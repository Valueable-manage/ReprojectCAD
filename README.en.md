# ReprojectCAD · 2D drawings to 3D CAD models with AI

[中文](README.md) | English

Turn a 2D engineering drawing into a 3D CAD model. A vision LLM reads the sheet and splits it into parts. The program measures the dimensions, builds the solids, projects the model back onto the drawing and returns every mismatch for correction.

**Input**: PDF, DXF, DWG, PNG, JPG. **Output**: STEP, B-Rep, OBJ, STL, GLB, and an AVEVA Marine (AM12) macro (experimental).

![Models built from one drawing by three LLMs](docs/images/compare.jpg)

Three test runs on the same real drawing, labelled with the LLM used: 212, 176 and 110 solids. The drawing itself is not shown, to protect its source.

> The user interface is in Chinese only.

## How it works

1. **Views.** The LLM looks at the whole sheet and marks the front, side and top views.
2. **Measuring.** It zooms in on details by itself. The program measures line positions and dimensions on the drawing; the LLM does not estimate them.
3. **Parts list.** Boxes, cylinders, cones, extrusions, revolved bodies, bent pipes and holes, each with position, dimensions and evidence.
4. **Comparison.** The program projects the parts into each view and finds edges that do not match, lines without a part, and parts on blank paper.
5. **Correction.** Mismatches go back to the LLM for up to 5 rounds, and the best round is kept. What the drawing cannot prove is listed for review.
6. **Export.** OpenCASCADE builds the solids, checks that they are valid and closed, and writes the files.

This is the route for PDF files and images. DXF and DWG files take another route: the program reads the entities directly and extracts views, outlines and dimensions, then the LLM writes the modelling plan. The measure-and-compare rounds above are not connected to that route yet.

## More results

![A storage tank, a stair platform and a ladder](docs/images/results.jpg)

| Sample drawing: bulk carrier | Modelling screen |
|---|---|
| ![Bulk carrier drawing and model](docs/images/sample-ship.jpg) | ![The interface while modelling](docs/images/running.jpg) |

Both pictures use the included DXF samples. The results came from the program's rule-based recognition, without an LLM.

## Getting started

You need 64-bit Windows 10/11, [Python 3.12 (64-bit)](https://www.python.org/downloads/) and about 3 GB of disk space.

1. Download this repository and extract it to a folder with a short path.
2. Double-click `start.bat`. The first start installs the dependencies. The browser then opens `http://127.0.0.1:8765/`.
3. Open 设置 → AI 模型 (Settings → AI model), choose a provider, enter your API key and test the connection. Every drawing needs an LLM.
4. Pick an included DXF sample or upload your own drawing, and start. To try the PDF route, upload `samples/四柱设备支座-测试图.pdf`.

Zhipu GLM, OpenAI, Alibaba Cloud Model Studio (Qwen), DeepSeek and any OpenAI-compatible endpoint can be used. The model must support **both image input and tool calling**.

For the drawing compared above, each run took about 4.5 to 12 minutes and 330,000 to 1,270,000 tokens. The cost depends on the model.

Optional:

- Separate window: double-click `start-desktop.bat` (needs Microsoft Edge WebView2).
- DWG files: install the free [ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter).

## Scope and limits

Best suited to dimensioned equipment outlines and part drawings with a front view plus a side or top view.

- The result is an outline model. **Do not manufacture from it without a check by an engineer.**
- Small parts may be missing or slightly off, and results vary between runs of the same drawing.
- Freeform surfaces are not supported. Ship hulls are simplified into waterline layers.
- The AM12 macro has only been tested in demo mode, not in a real AVEVA Marine installation.

## Privacy

- Drawing images, dimensions and text are sent to the LLM provider you choose. Make sure you are allowed to do that, and use an internal model for confidential drawings.
- Uploads, results and the API key (in plain text) are stored in `data/` on your computer. `.gitignore` excludes the folder. **Never commit or share it.**
- The server listens on `127.0.0.1` only.

## Project layout

| Path | Content |
|---|---|
| `core/agent.py` | LLM tools, prompts and main loop |
| `core/workbench.py` | Views, measuring, overlay and checks |
| `core/compare.py`, `core/shapes.py` | Part shapes and projection |
| `core/cad_worker.py`, `core/pml.py` | CAD solids and AM12 macro |
| `core/jobs.py`, `core/server.py` | Job flow and local API |
| `web/` | Front end in plain JavaScript and Three.js, no build step |
| `samples/` | 8 self-made sample drawings |
| `tests/` | 182 tests, no API key needed |

Run the tests:

```bat
.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -t .
```

## Third-party components

See [THIRD_PARTY.md](THIRD_PARTY.md) (in Chinese). AVEVA and AVEVA Marine are trademarks of AVEVA. This project is not affiliated with AVEVA.

# 第三方组件

随代码一起分发：

| 组件 | 许可证 |
|---|---|
| Three.js、OrbitControls（`web/vendor/`） | MIT，全文见 `web/vendor/three-LICENSE.txt` |

安装时由 pip 下载，不随代码分发：

| 组件 | 许可证 |
|---|---|
| FastAPI、Pydantic、ezdxf、ONNX Runtime、pyclipper | MIT |
| Uvicorn、Shapely、pywebview | BSD-3-Clause |
| python-multipart、OpenAI Python SDK、RapidOCR、OpenCV、CadQuery、cadquery-ocp | Apache-2.0 |
| pypdfium2 | BSD-3-Clause、Apache-2.0，以及 PDFium 依赖的许可证 |
| Pillow | MIT-CMU |
| NumPy | BSD-3-Clause 等 |
| VTK | BSD |
| CasADi | LGPL-3.0 或更高版本 |
| Open CASCADE Technology（经 cadquery-ocp） | LGPL-2.1，附例外条款 |

这里只列主要组件，完整清单见 `requirements.txt` 和 `requirements-cad.txt`。如果把依赖打进安装包再分发，请附上各组件的许可证文件。

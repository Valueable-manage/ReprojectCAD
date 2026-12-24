# ReprojectCAD · AI 二维图纸自动三维建模

中文 | [English](README.en.md)

把二维工程图变成 CAD 三维模型。多模态大模型负责看图和拆分零件，程序负责量尺寸、建实体，再把模型投影回图纸逐线核对，有差异就退回修改。

**输入**：PDF、DXF、DWG、PNG、JPG　**输出**：STEP、B-Rep、OBJ、STL、GLB，以及 AVEVA Marine（AM12）建模宏（实验性）

![同一张图纸，三个大模型的建模结果](docs/images/compare.jpg)

上图是同一张真实图纸的三次测试，标签为当次使用的大模型。为保护来源信息，不附原图。

## 工作原理

1. **分视图**：大模型查看整张图，标出主视图、侧视图和俯视图。
2. **测量**：大模型自己放大看细节，线条位置和尺寸由程序在图上量出，不靠大模型目测。
3. **列零件**：用长方体、圆柱、圆锥、拉伸体、回转体、弯管和孔描述模型，每个零件都有位置、尺寸和依据。
4. **对图**：程序把零件投影回各个视图，找出对不上的边、没有对应零件的线，以及画在空白处的零件。
5. **修正**：差异退回给大模型修改，最多 5 轮，保留最好的一轮。图纸证明不了的内容列为“待确认”。
6. **输出**：用 OpenCASCADE 生成实体，检查是否有效、闭合，再导出文件。

以上是 PDF 和图片的流程。DXF 和 DWG 走另一条流程：程序先直接读取图元，整理出视图、轮廓和尺寸，再由大模型生成建模方案，还没有接入上面的多轮量线和对图。

## 更多结果

![卧式储罐、斜梯平台和直爬梯的建模结果](docs/images/results.jpg)

| 示例图纸：散货船 | 建模画面 |
|---|---|
| ![散货船示例的图纸和模型](docs/images/sample-ship.jpg) | ![正在建模的界面](docs/images/running.jpg) |

这两张图用的是自带 DXF 示例，结果来自程序的规则识别，没有使用大模型。

## 快速开始

需要 Windows 10/11 64 位和 [Python 3.12（64 位）](https://www.python.org/downloads/)，磁盘预留约 3 GB。

1. 下载本仓库，解压到路径较短的文件夹。
2. 双击 `start.bat`。首次启动会自动安装依赖，之后直接启动，浏览器会打开 `http://127.0.0.1:8765/`。
3. 在“设置 → AI 模型”里选择接口，填写 API Key 并测试连接。所有图纸都需要大模型才能建模。
4. 选一张自带的 DXF 示例，或上传自己的图纸，开始建模。想试 PDF 流程，可以上传 `samples/四柱设备支座-测试图.pdf`。

支持智谱 GLM、OpenAI、阿里云百炼（通义千问）、DeepSeek，以及任何兼容 OpenAI 的接口。所选模型必须**能看图并支持工具调用**。

上面那张对比图纸，每次建模用了约 4.5 到 12 分钟、33 万到 127 万 token，费用取决于所选模型。

可选功能：

- 独立窗口：双击 `start-desktop.bat`，需要 Microsoft Edge WebView2。
- 读取 DWG：另装免费的 [ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter)。

## 适用范围和限制

适合带尺寸的设备外形图和零件图，最好有主视图，再加侧视图或俯视图。

- 结果是外形模型，**未经工程师核对，不要直接用于制造**。
- 小零件可能遗漏或有偏差，同一张图每次的结果也会不同。
- 不支持光顺曲面，船体用水线分层简化表示。
- AM12 宏只在演示模式下测试过，还没有在真实 AVEVA Marine 中验证。

## 隐私

- 建模时，图纸图像、尺寸和文字会发送给你选择的大模型接口。请先确认图纸允许外发，保密图纸请用内网模型。
- 上传的图纸、结果和明文 API Key 都保存在本机的 `data/` 文件夹。它已被 `.gitignore` 排除，**不要提交或分享**。
- 服务只监听本机地址 `127.0.0.1`。

## 目录结构

| 路径 | 内容 |
|---|---|
| `core/agent.py` | 大模型的工具、提示词和主循环 |
| `core/workbench.py` | 分视图、量线、叠图和检查 |
| `core/compare.py`、`core/shapes.py` | 零件形状和投影对比 |
| `core/cad_worker.py`、`core/pml.py` | CAD 实体和 AM12 宏 |
| `core/jobs.py`、`core/server.py` | 任务流程和本地接口 |
| `web/` | 前端：原生 JavaScript 和 Three.js，无需构建 |
| `samples/` | 8 张自制示例图纸 |
| `tests/` | 182 项测试，不需要 API Key |

运行测试：

```bat
.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -t .
```

## 第三方组件

见 [THIRD_PARTY.md](THIRD_PARTY.md)。AVEVA 和 AVEVA Marine 是 AVEVA 的商标，本项目与其没有关联。

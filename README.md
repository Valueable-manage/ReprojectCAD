# 2dto3d · AI 二维图纸自动三维建模

上传二维工程图，由多模态大模型识别视图、零件和尺寸，自动生成 CAD 三维模型。

![从二维图纸到三维模型](docs/images/cover.jpg)

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![Platform](https://img.shields.io/badge/Windows-10%20%2F%2011-14191c) ![CAD](https://img.shields.io/badge/CAD-OpenCASCADE-ff5a1f)

## 它能做什么

- **读多种图纸**：PDF、DXF、DWG、PNG、JPG，矢量图和扫描件都支持
- **AI 自己动手建模**：模型通过工具分视图、放大查看、量线、建模，再把结果叠回原图检查
- **尺寸由程序测量**：程序在图纸上量线并换算比例，不靠大模型目测
- **生成真正的 CAD 实体**：用 OpenCASCADE 建模，检查实体是否有效、闭合，并回读 STEP 核对
- **不确定就说不确定**：图纸证明不了的内容会列为“待确认”，交给人工复核
- **输出**：STEP、B-Rep、OBJ、STL，以及 AVEVA Marine（AM12）建模宏

## 效果

### 同一张图纸，三个大模型

![三个大模型的结果对比](docs/images/compare.jpg)

### 更多测试结果

![更多测试结果](docs/images/results.jpg)

以上是真实图纸的测试结果，标签为当次使用的大模型。为保护来源信息，只展示三维模型，不附原图。这些是外形模型，标为“待确认”的部分需要人工核对。

### 内置示例

![散货船示例](docs/images/sample-ship.jpg)

`samples/` 里有 8 张自制示例图纸，可以直接用来试。上图由规则算法识别，没有使用大模型。

### 建模画面

![建模画面](docs/images/running.jpg)

## 工作流程

```mermaid
flowchart LR
    A[上传图纸] --> B[AI 分视图]
    B --> C[放大查看、量线]
    C --> D[AI 提交零件]
    D --> E[叠回原图对照]
    E -- 有差异 --> C
    E -- 通过 --> F[生成 CAD 实体]
    F --> G[投影核对]
    G --> H[输出 STEP / OBJ / STL / 宏]
```

PDF 和图片走上面的流程。每张图最多调用 AI 20 次、建模 5 次，连续两次没有改进就收尾，避免无止境地消耗 token。DXF 和 DWG 目前走另一条流程，还没有接入这套工具。

## 安装

需要 Windows 10/11 64 位和 [Python 3.12](https://www.python.org/downloads/)，磁盘预留约 3 GB。

1. 下载或克隆本仓库，放到路径较短的文件夹
2. 双击 `安装.bat`，它会创建独立环境并安装依赖和 CAD 内核
3. 双击 `启动.bat`，浏览器会自动打开 `http://127.0.0.1:8765/`

想用独立窗口，双击 `桌面窗口.bat`（需要 Microsoft Edge WebView2）。读取 DWG 需要另装免费的 [ODA File Converter](https://www.opendesign.com/guestfiles/oda_file_converter)。

## 配置大模型

在界面的“设置 → AI 模型”里选择接口、粘贴 API Key，再点“测试连接”。模型必须能看图，并支持工具调用。

| 接口 | 环境变量（可选） |
|---|---|
| 智谱 GLM | `ZHIPUAI_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| 阿里云百炼（通义千问） | `DASHSCOPE_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| 自定义 / 内网模型 | 任何兼容 OpenAI 的接口 |

> **注意**
> - API Key 以明文保存在本机的 `data/settings.json`。`data/` 已被 `.gitignore` 排除，请不要手动提交。
> - 建模时，图纸裁图、尺寸和文字会发送给所选的大模型接口，请先确认图纸允许外发。

## 目录结构

```
app.py                 启动入口
core/                  后端
  agent.py               AI 用工具建模的主循环
  workbench.py           给 AI 用的工具：放大、量线、建模、对图
  ai_planner.py          各家大模型接口的适配
  prep*.py  ruler.py     图纸预处理、比例换算和测量
  cad_worker.py          在独立进程中生成和检查 CAD 实体
  projection_*.py        把模型投影回图纸核对
  pml.py  am12.py        生成 AM12 宏，演示或真实执行
  jobs.py  server.py     任务流程和本地 Web 接口
web/                   前端：原生 JavaScript 和 Three.js
samples/               示例图纸，可用 make_samples.py 重新生成
tests/                 自动化测试
```

## 测试

```bat
.venv\Scripts\python.exe -B -X utf8 -m unittest discover -s tests -t .
```

共 180 余项，不需要 API Key，也不会产生模型费用，全部跑完需要几分钟。

## 已知限制

- 只支持由长方体、圆柱、圆锥、拉伸体、回转体、弯管和孔组成的模型，不支持光顺曲面
- 供应商外形图和扫描件只能建外形，小零件可能遗漏，结果需要人工确认
- 船体用水线分层简化表示，不是光顺曲面
- AM12 宏已通过演示模式测试，还没有在真实 AM12 环境中验证
- 大模型每次的结果会有差异

## 技术栈

Python · FastAPI · OpenCV · RapidOCR · OpenCASCADE（CadQuery）· JavaScript · Three.js

## 第三方组件

`web/vendor/` 内含 [Three.js](https://threejs.org/)，使用 MIT 许可证。AVEVA Marine 是其权利人的商标，本项目与其没有关联。

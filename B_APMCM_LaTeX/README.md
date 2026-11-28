# 2026 APMCM B题 LaTeX 工程

英文底稿取自团队仓库的 `51d2085cca89cb0090969f6ea46fc53b57d7cc3c` 提交。项目以当届 `apmcmthesis` 类为基础，采用 MCMICM-skill 的欧拉奖配色，并参照 2025 年 MCM/ICM D 题 2519935 样稿排版。

- `main.tex` 是入口，`team-number.tex` 保存正式队号。
- `sections/` 下分别是摘要、正文、参考文献和附录，可直接编辑。
- 第1页和第2页使用2026 APMCM模板的摘要页与目录页结构。第3张起为正文，按官方模板从第1页编号。目录显示到三级，带点线和页码。
- 校样默认在参考文献结束。正式提交如需恢复逐炉图表和软件与源码附录，在 `main.tex` 将 `\paperappendixfalse` 改为 `\paperappendixtrue`。
- 正文插图基于团队仓库的 `c16d95b62d6ac9ba04d478d3c4bddbbc1b6de39f` 提交。图3图注写明五步预处理。图14标记样本终点，图15(b)用下箭头注明超出显示范围的R²。
- `figure-source/` 保留图1、6、7、14、15的重绘脚本和所用的冻结输入。在工程目录用 Python 运行对应脚本会更新 `figures/` 中的PDF。需要 NumPy、pandas 和 Matplotlib。
- 参考文献按首次引用顺序排列。重新运行 `prepare_paper.py` 会从原稿覆盖生成的章节，请先备份人工修改。
- `source-listings/` 是附录使用的源码文本。非ASCII字符显示为Unicode转义，便于排版。

在本目录运行两次 `xelatex main.tex`，或运行 `latexmk -xelatex main.tex`。在 Overleaf 中将编译器设为 XeLaTeX。正文、图、表和引用均已排入本项目，编译不需要外部仓库或竞赛数据。

正式报名号保存在 `team-number.tex` 中。

打开 [PDF 校样](APMCM-B-preview.pdf) 查看最新版。校样共25页，图15在PDF第22页，三个无外框的子图自上而下排列，分别附有图内说明。

## 2026-11-28 更新：图1、图2

- `figures/fig01_dual_modal_schematic.pdf` 和 `figures/fig02_framework.pdf` 已换成新版：AI 生成无字底图，再用代码叠加英文。源文件和底图在仓库的 `paper_figures/`（`fig01_dual_modal_schematic.py`、`fig02_framework.py`、`base/`）。
- 图1宽度改为 0.75（`sections/body.tex` 与 `prepare_paper.py` 已同步）。旧的手绘脚本改名为 `figure-source/draft_fig01_schematic.py`，避免运行后覆盖新图。
- 重新编译后正文仍为 23 页（Page x of 23），没有因为新图增加页数。
- 摘要和关键词同在第1页，目录在第2页。摘要用11磅，正文用12磅，正文含参考文献共23页。长公式逐行居中，数学除法以分式显示。

## 2026-11-28 下午：五轮语言与排版精修

- 摘要重写：先写背景和实践意义，再分 Data / Task 1 / Task 2 / Task 3 / Robustness 五段；三问篇幅相当，时延公式单独成行，正好排满一页。
- 正文：句首不再一律是 We 或 Figure；图号放进句末括号；长段落拆成 `▸ Step` 小标题、项目符号和 (i)(ii)(iii)；每个编号公式都在结果段被回指。
- 图注统一为一行名词短语；章节标题都不换行；行内斜杠分数改成编号公式里的上下分式（图 12、13 的图例也改了）。
- 表格统一用 tabularx，单元格不换行、表头底色连续；删掉与图重复的行；新增表 6（累计排放 AIC）、表 10（三种工况 RMSE）、表 11（逐炉 R²）和算法 1（在线 DSS）。
- 图 15 改为两行紧凑布局，去掉了图内说明文字；新增图 16（三问灵敏度），脚本是 `figure-source/fig16_sensitivity.py`。
- 版面：`\flushbottom` 加零章节罚分，每页排到底；正文 Page 1–25。check_paper：0 FAIL。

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

## 第六轮修改（语言过渡 + 黑白正文 + 暖色图）

- 语言：摘要和正文的过渡与逻辑都重新润色；摘要里不再有单独成行的公式，时延公式改为行内上下分式；删除三个 "Task k in one sentence" 框，改为每问末尾的承上启下段落（交代本问结果如何进入下一问）。
- 正文全黑：表格去掉表头底色和重点行底色（重点行只保留加粗），`▸ Step` 的标记改为黑色，代码清单也改为黑白。
- 暖色图：图 5、9、12、16 改用暖色板（陶土红、橙、琥珀、桃色，取自 O 奖论文 2519935、2611034、2608346、2500759 的暖色），分别在第 3、5、6、8 节，彼此不相邻。图的布局没有改动。色板定义在 `figure-source/style.py` 和 `paper_figures/style.py` 的 `use_warm()` 中。
- `figures/png/` 是各图的 PNG 预览，供 `B题论文文稿.md` 在 GitHub 上显示。

## 第七轮修改（评委视角复查）

- 语言：去掉正文中残留的斜杠（766.5/769.9 nm）；"Each component" 改为 "The two leading components"，和后面只列出两个分量对应；6.4.3 节的分组数据注明是中位时延；补上 59 vol.% 的单位；统一美式拼写（modeled）；第 8 节和 9.3 节两处措辞改得更准确、不夸大。
- 图：图 5 纵轴标签改为 "Required-to-supplied O₂ ratio"，不再用斜杠；图 9 三维子图的刻度字号从 5.5 pt 增大到 6.6 pt；图 12(a) 放宽纵轴，图例不再压住数据点，"30.4 s" 标签移到曲线下方；图 12(c) 的置信带改为浅色。

## 第八轮修改（评委视角复查：数字一致性与细节）

- 数字核对（均对照 `B_results/tables` 原始 CSV）：
  - 计数器步长补注 "4.72 m³ in Heat 3"，与图 4 一致；4.73 是十个炉次的中位数。
  - 24 s 窗口的降幅由 24–40% 改为实际的 24–39%。
  - 表 12 的 2.5%/2.2%/2.1% 注明是十炉均值，避免和 5.2.1 节的 0.65–3.6% 看起来矛盾。
  - 第 3 节开头的 "about 1,400 spectra" 改为准确范围 775–1,555。
- 逻辑：第 8 节 Task 2 一条原来用 "therefore" 同时推出三个结论，其中两个其实来自表 12，现在分开写；7.3.3 节 "30-s transport delay" 改为 "flue-gas delay of about 30 s"（纯输运时延约 25 s，30 s 包含混合）。
- 长句：拆开 4 个超过 45 词的句子，并把引言里 215 词的大段从文献综述处分成两段。
- 图：图 6 的时间变量从 s 改为 ξ，与式 (3) 一致，也避免横轴出现 "s − t (s)"；图 8(b) 的图例移到曲线下方的空白处。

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

## 第九轮修改（文字表达 / 排版美观 / 图的直观性）

- 文字：
  - "therefore" 原来用了 16 次，换掉 6 处（As a result、thus、Consequently、In short，或改写句子），读起来不再单调。
  - 结论首句改为 "We develop"，和全文口吻一致。
  - 删掉三处重复：6.4.1 节复述表 7 的数值、6.4.2 节和表 8 段落重复的 24–34 s、9.3 节和结论建议 (1)(3) 重复的一句。
  - 两条建议各精简一行。
- 排版：表 7 删掉正文没用到的 4.75 和 5.5 两列，字号从 footnotesize 恢复为 small，不再拥挤；图 14 宽度改为 0.86，正文保持 25 页。
- 图：
  - 图 10、11 原来阶段 I 和 III 的底色几乎一样，现在改为蓝紫、桃、浅灰、粉四种可以区分的底色。
  - 图 14 把正文提到的两个低覆盖率炉次（Heat 1 和 Heat 3）都加了底色和 "low coverage" 标注，正文也注明 "shaded in Figure 14"；去掉曲线末端没有说明的圆点。

## 第十轮修改（评委复查：图表规范与引用顺序）

- 图的引用顺序：7.2 节不再提前引用 Figure 15a，改在 7.3.3 节统一说明图 15 的 (a)(c) 两个子图。现在图按编号顺序首次出现，质检从 1 WARN 变为 0 WARN。
- 表格：表 9、10 的 RMSE 注明单位 vol.%，表 3 的表头改为 "Log RMSE on corrupted pixels"；三张两行表头的表补上 booktabs 分组短线（cmidrule），一眼能看出 CO、CO₂、Spike detection 各管哪几列。
- 目录：章节号从 "1." 改为 "1"，和正文标题一致。
- 图 15(a)：热图上方直接标出 "median R² = −0.02"，不用回正文就能读出单炉模型无法迁移的结论。

## 第十一轮修改（精简图中的箭头和标注短语）

- 图 1(b)：原来有 6 个标签、5 个箭头。现在只保留正文用到的三处：Spectrometer（real time）、Flue-gas duct（ΔV_pipe）和 Gas analyzer（delayed），都直接贴在对象旁边，不用箭头。火焰、氧枪和熔池从画面上就能认出来，不再标注。
- 图 6：删去两条长箭头和说明短语（"bath event (flame sees it)"、"analyzer sees it at t_arr"）；原点的星号和到达点已由横轴标题与第 4 节正文说明。
- 图 7(c)：K 767 nm 和 Na 589 nm 两个标签直接放在对应谱线上方，不再用箭头。
- 图 15：(b) 去掉向下的箭头、图例里的 off-scale 条目和 "0.59" 引线，"−1.04 (off-scale)" 两行居中放在 120 s 高亮带内，"0.908" 直接标在点的上方；(c) Na、K 峰的标签贴在峰旁，不再用引线。
- 图 12、16 只有一两条很短的引线，信息必要，保留。

## 第十二轮修改（图 15(b) 纵轴范围）

- 图 15(b) 纵轴范围改为 −1.2 到 1.12，刻度为 −1、−0.5、0、0.5、1。120 s 时 CO₂ 滞后读数的 R² = −1.04 现在直接画在图里，不再需要 "off-scale" 标注。新增一条 R² = 0 的点线作参考，图例移到右下角空白处。
- 7.3.3 节相应改写：引导句点明 "DSS 随探头间隔增大只缓慢下降，而直接沿用滞后读数会崩溃"；第一条要点分别写出 CO 的 0.593 和 CO₂ 的 −1.04，并说明后者比直接预测该炉均值还差。

## 第十三轮修改（联立公式、句首逻辑词、图 6、表 12）

- 联立公式：式 (4)(6)(7)(11)(15)(19)(21)(23) 原来是两式并排或用 gathered 堆叠，现在统一改为左大括号加 aligned 对齐，和 O 奖论文的写法一致。式 (12) 中的 V_end 定义移到正文的 where 从句里。
- 符号冲突：门函数 g(V) 改为 h(V)，Smith 修正增益 g 改为 κ，g 只保留为气体下标（E_g）。
- 句首逻辑词：统计 10 篇 O 奖论文，约 22.8% 的句子以连接词开头，而本文原来只有 11.5%。我按句间实际关系补了 35 处（However、In contrast、By contrast、Here、Next、Finally、In addition、Furthermore、Notably、Nevertheless、Accordingly、To capture/recover/prevent… 等），比例提到 22.3%。
- 图 6：五角星原来画在坐标原点，压住了纵轴的 "0"；现在坐标轴从 −2.5 和 −10 起，五角星落在图内。
- 表 12：从第 8 节导语和要点之间移到三条要点之后；改用 tabular* 均匀铺满版心，四列居中，不再整体偏左。
- 版面：
  - 公式上下间距由 12 pt 收紧到 8 pt。
  - 参考文献改为 small 字号并收紧条目间距。
  - 几张图略缩到原来的 0.94–0.96 倍：图 4、8、10、11、15、16。
  - 删除 9.1 节与结论重复的 "Practical soft sensor" 一条。
  - 图 14 限定放在页顶，避免半句话夹在表和图之间。
- 已合并王壹的附录提交（62584a5，附录开启）：正文和参考文献为 Page 1–25，附录从 Page 26 开始，目录仍是一页。

## 第十四轮修改（摘要精修 + 正文排版瑕疵）

- 摘要（`sections/summary.tex`）：
  - 改为 6 段结构：问题与框架 → 预处理过渡段（"Before modeling, data diagnosis resolves three anomalies…"）→ For Task 1/2/3（难点 → 模型 → 定量结果 → 意义）→ 稳健性与工程价值收尾段（"Sensitivity analyses confirm…"）。
  - 共 525 词，we/our 出现 0 次；加粗只用于模型名和关键数字；Keywords 改为 Title Case。
  - τ(Q) 改为 5 + 127.1/Q，并锁定在同一行，不跨行。
  - 摘要页单独使用 `\raggedbottom`，Keywords 下方留白 1.15 cm。
  - 类文件里的标题改为 "2026 APMCM Summary Sheet"。
  - Task 3 段写明延时对齐的作用，用的是表 9 中对应的两个值：对齐后合并训练为 0.663，未对齐为 0.327。0.658 是软门控 DSS 的值，不是与 0.327 对比的同一个模型。
- 正文：
  - `\assume` 宏禁止在一条假设内部分页。
  - 算法 1 限定放在页顶；7.3.1 节三条结论和 regime 三条要点都不再被表格打断。
  - "Recommendations…" 与列表之间加入 `\nopagebreak`，并设 `beginpenalty=10000`。
  - 图 1 的图源移到图注；正文 Heat 3 算例改为 127.1/4.8。
  - 表 1 描述列首字母大写。
  - 表 11 的气体名改为 multirow，并新增 Mean 列（与表 9 同源）。
  - 精炼 Task 1、Task 2 节末的过渡句，删除 7.3 节末 "In summary" 段。
  - 结论改为两段总括 + 三条建议。
- 页数：正文和参考文献为 Page 1–25，第 25 页底部留白 4.89 cm；附录从 Page 26 开始；`\addtocontents{toc}{\protect\setcounter{tocdepth}{1}}` 已在 `\ifpaperappendix` 块中；目录为一页。

## 第十五轮（最终微调与提交版）

- 数据：6.2 节 CO₂ 与累计耗氧的 Spearman ρ 由 −0.13 改为 −0.12（`B_results/tables/q2_spearman_mean.csv` 中为 −0.1240）。
- 摘要：
  - "wears rapidly"。
  - Task 3 首句改为 "Real-time prediction must remain strictly causal, …"。
  - 三项并列统一使用牛津逗号。
  - 为保持单页并留出 1.15 cm 底部空白，另外压缩了 4 处短语，数值未改。
- 正文：
  - 6.4.3 节首句和第 8 节 "Overall" 两处措辞收紧。
  - 5.1 Step 4、6.3 Step 2、7.2 Step 3 三处精简，消除孤行。
  - 算法 1 改为 `[!hb]`，排在式 (23)(24) 之后。
  - 8 个大括号方程组统一左对齐。
  - 图 14 宽度设为 0.81。按要求的 0.83 编译后，7.3.3 节第 1 条要点仍会跨页；0.81 时三条要点不再被截断。
- 附录：18 个图注删去末尾句号；4 段代码加 `baselinestretch=0.92`。
- 编译核验：XeLaTeX 连续编译 3 遍（第 2 遍后 rerunfilecheck 仍提示需要重跑，第 3 遍后稳定）。
  - 摘要和目录各一页；正文和参考文献为 Page 1–25，第 25 页底部留白 4.89 cm；全文收尾于 Page 40 of 40。
  - 0 overfull、0 undefined、无 `??`、无中文字符。
- 提交版 PDF：`B_APMCM_LaTeX/Bapmcm26307743.pdf`。

## 第十六轮（正文英文语言精修）

- 逻辑与中式表达 4 处：
  - 假设 1 的 Justification 改为 "advective transport"。
  - 3.3 节末句改为说明 24 s 窗口如何在去拍频与时间分辨率之间取舍。
  - "grow with opposite timing"。
  - "outside the training domain"（2 处）；"prediction-interval exceedances"。
- 用词升级：
  - observe、wears rapidly、"The problem poses four requirements"、"expressed in oxygen units (Section 4)"、"three fundamentals"、删去 "Here,"、"match the original identically"、"appears in"。
  - 10% 遮挡测试统一用 mask/masking/masked（含表 4 标题），rebuilt 改为 reconstructed，"confirms that cross-wavelength correlation governs completion accuracy"。
  - "introduces a finite chemical lag"、"consolidates"、"sets the required prediction lead time"、"Figures 15a and 15c quantify …"、"These limitations point directly to three extensions"、"with minimal recalibration"。
- 平行结构：第 4 节列表 "Both tasks" 首字母大写；正文 27 处三项及以上并列补齐牛津逗号。
- 核验：XeLaTeX 编译 3 遍；摘要和目录各一页；正文和参考文献为 Page 1–25（第 25 页留白 4.89 cm）；全文 Page 40 of 40；0 overfull、0 undefined、无 `??`；未出现所列 AI 套话。

## 第十七轮（图表不再打断连贯段落；图 1 图注）

- 原因：图表原来使用 `[!htbp]` 浮动，常被放到下一页页顶，而上一页最后一段还没写完，于是同一段话被图表隔开。涉及图 8、11、12、14、15 和表 6、8、11。
- 修改：
  - 这 8 个图表改为 `[H]`，固定在段落之间。
  - 图 12 移到 6.4.2 节段末；图 14 放在 7.3.2 节首段之后；图 15 放在 "Probe correction…" 段之后。
  - 逐页核对：正文中所有图表前后都是完整段落。
- 页数：`[H]` 会多占约 3 行。为此做了以下调整，正文和参考文献仍为 Page 1–25，全文 Page 40 of 40：
  - 图 14、15 略缩为 0.78 和 0.92。
  - 参考文献条目间距 0 pt；"References" 标题上方间距略收紧。
  - 删去 9.3 节与结论重复的最后一句。
  - 结论首段和建议 (2) 各精简几个词。
- 图 1 图注改为一行："Basic oxygen converter: (a) hot-metal charging; (b) dual-modal sensing"，去掉了图片来源。
- 合并王壹的附录 C（AI 使用报告，492e075）后，全文为 Page 43 of 43，正文和参考文献仍为 Page 1–25。附录 C 中 `\texttt{solve_pfd_kinetics}` 原来不能断行，溢出版心 31 pt，现在允许在下划线处断行；表 `ai_summary` 在前一段末补了引用。质检 0 FAIL、0 WARN。

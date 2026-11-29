# B 题论文文稿（英文正文，v3：与 LaTeX 终稿同步）

> 使用说明（这一部分不进入论文）
> - 本文稿由 `B_APMCM_LaTeX/sections/*.tex` 自动转换生成，内容与 `B_APMCM_LaTeX/APMCM-B-preview.pdf` 一致；公式、图、表、参考文献编号均取自 LaTeX 编译结果。
> - **以 LaTeX 为准**：今后修改请直接改 `sections/*.tex`，不要再运行 `prepare_paper.py`（它会用本文件覆盖 LaTeX 中的人工排版）。
> - 图片为 PDF 矢量图的 PNG 预览（`B_APMCM_LaTeX/figures/png/`）；图 5、9、12、16 使用暖色板，其余沿用 Euler 冷色板。

---

# Seeing the Off-Gas Before It Arrives: Low-Rank Flame Spectroscopy and Plug-Flow Soft Sensing in Basic Oxygen Furnaces

# Summary

Endpoint control in basic oxygen steelmaking depends on how fast carbon leaves the bath. Operators follow this rate through two sensors: a spectrometer sees the mouth flame instantly, whereas a flue-gas analyzer measures CO and CO$`_2`$ only about half a minute later, through a sampling probe that wears quickly in the hot, dusty gas. Reading the off-gas state from the flame would therefore give an earlier signal and spare the probe. To this end, we build a **Delay-Aware Dual-Modal Framework** that cleans both data streams, quantifies the variable transport lag and predicts the off-gas composition ahead of the analyzer.

**Data preprocessing.** We first repair three defects: the corrected Attachment 1 restores the missing gas records, oxygen increments reveal a 1-s step for Heat 5, and a 24-s regression slope removes an 11-s beat of the oxygen counter. A carbon–oxygen balance further shows that reading CO and CO$`_2`$ as flow rates would demand **5.5–6.5 times** the supplied oxygen, so we treat the readings as volume fractions.

**Task 1: outlier removal and continuous spectra.** Strong flicker makes filters along time mistake normal frames for outliers. Because neighboring wavelengths move together, our **Rank-Constrained Robust Low-Rank (RLR)** model instead splits each log spectrum into three physical components and sparse outliers, then smooths the components into a continuous surface. The first two components track flame brightness and color. In injection tests, RLR reaches a spike $`F_1`$ of **0.89** against 0.22 for a Hampel filter and rebuilds hidden pixels within **2.0%**. Its outliers sit on the potassium and sodium lines, which later inform Task 3 the most.

**Task 2: oxygen–gas relation and variable delay.** After reconstructing six process curves, we express the gas against cumulative oxygen rather than time. A piecewise-linear fit then reveals four blowing stages with breakpoints at **23%, 43% and 90%** of total oxygen ($`R^2`$ = 0.956–0.997). To quantify the delay, a **Plug-Flow Delay (PFD)** model treats the duct as a fixed volume swept by the gas. In the oxygen coordinate, all ten heats collapse onto one curve ($`R^2`$ = 0.976), which calibrates an equivalent duct volume of **127.1 m$`^3`$**. The delay is thus 5 s of mixing plus the time needed to sweep this volume, $`\tau(Q) = 5 + \tfrac{127.1}{Q}`$ s, and it shortens from 47.4 s at 3 m$`^3`$/s to **30.4 s** at 5 m$`^3`$/s. A model-free windowed cross-correlation confirms this inverse dependence (Spearman $`\rho = -0.75`$, $`p = 3.4\times10^{-9}`$).

**Task 3: real-time off-gas prediction.** The predictor must be causal, target a delayed reading and learn from ten heats. Our **Dual-Modal Soft Sensor (DSS)** therefore projects each new frame onto a cross-heat low-rank basis from Task 1, aligns the target with the PFD map of Task 2, and weights training heats by similarity to the new heat. Alignment matters most: without it, the CO$`_2`$ $`R^2`$ halves. Under leave-one-heat-out validation, the zero-probe DSS reaches mean $`R^2`$ of **0.873** for CO and **0.658** for CO$`_2`$. A Smith-type correction with one probe reading every 120 s (**99.6% fewer readings**) lifts them to **0.908** and **0.695**, 30 s ahead of the analyzer.

**Robustness and value.** Perturbing the duct volume by $`\pm`$<!-- -->10% shifts the zero-probe $`R^2`$ by at most 0.003, and the stage and delay results hold for both converter groups. Flame spectra can thus replace nearly all probe readings and give endpoint control an earlier, cheaper signal. In practice, one probe reading every 60–120 s keeps the CO $`R^2`$ above 0.90.

**Keywords:** robust low-rank decomposition; plug-flow delay; soft sensor; leave-one-heat-out validation; Smith predictor; basic oxygen furnace

# Introduction

## Background

Basic oxygen steelmaking turns hot metal into steel by blowing high-purity oxygen through a lance at supersonic speed. Silicon, manganese, phosphorus and carbon are oxidized in turn, and the carbon leaves the bath as CO and CO$`_2`$, the main components of the converter off-gas. Ending the blow at the right moment, when the carbon content and the temperature of the steel reach their targets together, is the central task of converter operation \[1\]. Operators follow the progress of decarburization through two sensors:

- a **spectrometer** at the converter mouth, which records the flame radiation every 0.5 s;

- a **Raman analyzer** at the flue-gas bend, which records the CO and CO$`_2`$ contents at the same rate.

However, these two sensors see the same reactions at different times. Flame radiation responds to the bath immediately, whereas the gas must first travel through the hood and the duct (Figure 1b). A decision based on the analyzer therefore refers to a bath state that is already about half a minute old. Moreover, the sampling probe wears quickly in the hot, dusty duct, so frequent sampling is costly.

Earlier studies have analyzed large converter flame-spectrum data sets with the Hilbert–Huang transform \[2\] and designed soft sensors for processes with variable time delay \[3\]. Combining the two ideas points to a soft sensor that reads the off-gas state from the flame: it would deliver the signal earlier and call on the probe only occasionally. For orientation, Figure 1a shows a converter shop during hot-metal charging (DDEKK, Wikimedia Commons, CC0).

![Figure 1](B_APMCM_LaTeX/figures/png/fig01_dual_modal_schematic.png)

*Figure 1: Dual-modal sensing at the basic oxygen converter*

## Restatement of the Problem

For each of ten heats, the problem provides the full-process flame spectra (2,047 wavelengths at a 0.5-s step), the cumulative oxygen consumption and the CO and CO$`_2`$ readings. Four requirements follow from it:

- **Task 1.** Remove the outliers in the spectral data, reconstruct a continuous spectral surface and draw the three-dimensional spectra of all ten heats.

- **Task 2.** Clean and reconstruct the lance flow, cumulative oxygen, CO, CO$`_2`$ and cumulative emissions; relate the gas signals to the oxygen consumption; and compute the flue-gas delay under different lance flows.

- **Task 3.** Building on Tasks 1 and 2, predict the flue-gas information in real time from the flame spectra and test the prediction on all ten heats.

- **Combination requirement.** Combine the models learned from different heats, as a whole or by groups, so that the combined model performs well on all ten heats.

## Our Work

Our work follows a *diagnose–model–predict* pipeline in which each stage feeds the next (Figure 2):

- **Data diagnosis** (Section 3) fixes the time axis, the lance flow and the physical meaning of the gas readings, on which every later model depends.

- **The foundation** (Section 4) builds a plug-flow arrival-time map that links each flame frame to the delayed gas reading it produces, using cumulative oxygen as the clock.

- **Task 1** (Section 5) learns a low-rank model of the flame spectra that removes outliers and supplies a compact spectral representation.

- **Task 2** (Section 6) partitions each blow into chemical stages and calibrates the duct volume that sets the flow-dependent delay.

- **Task 3** (Section 7) feeds the spectral basis of Task 1 and the delay map of Task 2 into a causal soft sensor, which combines heat-level models and corrects itself whenever a probe reading arrives.

![Figure 2](B_APMCM_LaTeX/figures/png/fig02_framework.png)

*Figure 2: Integrated modeling framework*

# Assumptions and Notations

## Assumptions

We make five assumptions to simplify the problem; each is justified below and tested or used later in the paper.

- **Assumption 1:** The gas in the duct moves as a plug flow with mild mixing. *Justification:* the duct is long and narrow compared with its diameter, so axial mixing is small relative to transport \[4\]. A first-order lag represents the remaining mixing, and Section 8 tests its time constant.

- **Assumption 2:** The flue-gas flow is proportional to the lance oxygen flow. *Justification:* decarburization consumes most of the blown oxygen during the main blow, so the gas generated per second scales with the oxygen supplied per second. This allows Section 4 to measure the duct in oxygen units.

- **Assumption 3:** The spectrometer has no measurement delay. *Justification:* the flame is observed optically at the converter mouth, and the optical response is far faster than the 0.5-s sampling step. The flame therefore serves as the real-time reference in Sections 6 and 7.

- **Assumption 4:** The analyzer reports volume fractions. *Justification:* under the flow-rate reading, the gas would violate the carbon–oxygen balance by a factor of about six (Section 3.4), whereas the volume-fraction reading matches the typical composition of converter gas.

- **Assumption 5:** Frame-to-frame flame flicker is random variation around a trend. *Justification:* turbulent combustion at the converter mouth drives rapid flicker that neighboring frames cannot predict (Section 5.2.2). The model treats flicker as a residual rather than a signal to reproduce.

## Notations

Table 1 lists the main symbols; we define symbols used only locally where they appear.

**Table 1: Notations**

| **Symbol** | **Description** | **Unit** |
| --- | --- | --- |
| $k$ | heat index, $k = 1,\dots,10$ | – |
| $I(t,\lambda)$ | flame intensity at time $t$ and wavelength $\lambda$ | counts |
| $\boldsymbol{X}$ | log-intensity matrix (time $\times$ wavelength) | – |
| $\boldsymbol{L}, \boldsymbol{S}$ | low-rank and sparse parts of $\boldsymbol{X}$ | – |
| $r$ | rank of $\boldsymbol{L}$ | – |
| $V(t), Q(t)$ | cumulative oxygen consumption and lance oxygen flow | m$^3$, m$^3$/s |
| $p(t)$ | blowing progress, $V(t)$ relative to total oxygen $V_{\mathrm{end}}$ | – |
| $y_{\mathrm{CO}}(t), y_{\mathrm{CO_2}}(t)$ | CO and CO$_2$ readings of the analyzer | vol.% |
| $E_{\mathrm{CO}}(t), E_{\mathrm{CO_2}}(t)$ | time integrals of the gas readings | vol.%$\cdot$s |
| $\Delta V_{\mathrm{pipe}}$ | equivalent duct volume in oxygen units | m$^3$ |
| $T_{\mathrm{mix}}$ | mixing time constant | s |
| $\tau(Q)$ | flue-gas delay at lance flow $Q$ | s |
| $t_{\mathrm{arr}}(t)$ | arrival time at the analyzer of gas generated at $t$ | s |
| $\hat{y}(t)$ | real-time prediction of the delay-aligned reading | vol.% |
| $N_{\mathrm{p}}$ | probe sampling interval | s |

# Data Preprocessing

Each attachment holds 775–1,555 spectra of 2,047 wavelengths together with the matching oxygen and gas records. Every later model depends on three items: the time axis, the lance flow and the meaning of the gas readings. Here, a five-step workflow examines them before any modeling (Figure 3), and Table 2 summarizes the ten heats after preprocessing.

![Figure 3](B_APMCM_LaTeX/figures/png/fig03_preprocessing_workflow.png)

*Figure 3: Data preprocessing workflow*

**Table 2: Overview of the ten heats after preprocessing**

| **Heat** | **ID** | **Group** | **Frames** | **Step (s)** | **Time (min)** | **O$_2$ (m$^3$)** | **Saturated (%)** |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 6B03205 | 6B | 1479 | 0.5 | 12.3 | 3394 | 0.00 |
| 2 | 6B03206 | 6B | 1311 | 0.5 | 10.9 | 3321 | 0.00 |
| 3 | 6B03270 | 6B | 1413 | 0.5 | 11.8 | 3331 | 0.00 |
| 4 | 6B03271 | 6B | 1420 | 0.5 | 11.8 | 3427 | 0.00 |
| 5 | 6C02057 | 6C | 775 | 1.0 | 12.9 | 3540 | 0.27 |
| 6 | 6C02058 | 6C | 1343 | 0.5 | 11.2 | 3340 | 0.22 |
| 7 | 6C02059 | 6C | 1555 | 0.5 | 13.0 | 3601 | 0.00 |
| 8 | 6C02060 | 6C | 1373 | 0.5 | 11.4 | 3307 | 0.01 |
| 9 | 6C02107 | 6C | 1459 | 0.5 | 12.2 | 3406 | 0.07 |
| 10 | 6C02108 | 6C | 1461 | 0.5 | 12.2 | 3489 | 0.08 |

## Two Converter Groups and a Common Wavelength Grid

The wavelength calibrations split the heats into two groups. Heats 1–4 (prefix 6B) cover 340.535–1027.963 nm, whereas Heats 5–10 (prefix 6C) cover 339.390–1023.303 nm; both grids have 2,047 points. Such different calibrations suggest two converters or two instruments, which later serve as a natural grouping of the heats. To compare the heats directly, we interpolate every spectrum onto a common grid from 341 to 1023 nm with a 1-nm step.

In addition, pixels that reach the 16-bit limit of 65,535 counts are saturated: their true values are only known to exceed this limit. We therefore exclude these pixels from every fit rather than use them as measurements. Saturation occurs mainly in the 6C group and affects at most 0.27% of the pixels of a heat (Table 2).

## Corrected Attachment 1 and the Heat 5 Time Step

Because the original Attachment 1 contains only zeros in both gas columns, we use the corrected file, whose spectra and oxygen records match the original value for value.

However, Heat 5 needs a closer look: it has only 775 records, yet it consumes 3,540 m$`^3`$ of oxygen, as much as the other heats. Three observations indicate that its time step is 1 s rather than 0.5 s:

1.  a 1-s step yields a blowing time of 12.9 min, well within the 10.9–13.0 min range of the other heats;

2.  its oxygen increment per record is twice the typical value;

3.  its counter-beat spacing (Section 3.3) is 3 s instead of 11 s.

Accordingly, we adopt the 1-s step and evaluate the 0.5-s alternative in the sensitivity analysis.

## Beat Artifact of the Oxygen Counter

A second artifact hides in the oxygen record, whose cumulative value does not grow smoothly. The counter advances in steps of about 4.73 m$`^3`$ (4.72 m$`^3`$ in Heat 3), and the median step varies by at most 0.03 m$`^3`$ among the ten heats. Updates arrive roughly once per second, while the logger samples every 0.5 s. Because the two clocks drift against each other, the counter skips one update about every 11 s and then reports a double step (Figure 4a). As a result, direct differencing turns a nearly constant flow into a periodic spike train between zero and twice the true value.

To recover a clean lance flow, we take two steps. First, isotonic regression keeps $`V(t)`$ non-decreasing. Second, we estimate the flow as the least-squares slope of $`V`$ over a sliding window $`\mathcal{W}_t`$ of length $`W`$:

``` math
\hat{Q}(t) = \frac{\sum_{i \in \mathcal{W}_t} (t_i - \bar{t}\,)\bigl(V_i - \bar{V}\bigr)}{\sum_{i \in \mathcal{W}_t} (t_i - \bar{t}\,)^2}, \tag{1}
```

where $`t_i`$ and $`V_i`$ are the samples inside the window and $`\bar{t}`$, $`\bar{V}`$ their means. A window of $`W = 24`$ s spans about two beat periods, so the skipped and doubled steps cancel inside the sums of Eq. (1).

![Figure 4](B_APMCM_LaTeX/figures/png/fig04_o2_counter_beat.png)

*Figure 4: Oxygen-counter beat artifact in Heat 3*

By contrast, shorter windows leave the beat visible in the main blow of Heat 3 (Figure 4b). The 5-s slope still oscillates between 4 and 6 m$`^3`$/s, and the 12-s slope keeps a visible ripple. With $`W = 24`$ s, the residual standard deviation of the flow falls from 0.27 to 0.16 m$`^3`$/s in Heat 3 and by 24–39% in the other heats. Conversely, a longer window would remove more ripple but also blur real changes of the lance flow, so 24 s is the shortest window that covers two full beats.

## Carbon–Oxygen Balance Check

The problem describes the CO and CO$`_2`$ values as volume flow rates in m$`^3`$/s, a reading that a carbon–oxygen balance can test. Specifically, producing one volume of CO consumes half a volume of O$`_2`$, and producing one volume of CO$`_2`$ consumes one volume of O$`_2`$. If the readings were flow rates, the ratio of stoichiometric oxygen demand to blown oxygen supply would be

``` math
\alpha_{\mathrm{app}} = \frac{0.5\,E_{\mathrm{CO}}(t_{\mathrm{end}}) + E_{\mathrm{CO_2}}(t_{\mathrm{end}})}{V(t_{\mathrm{end}})}, \tag{2}
```

where $`t_{\mathrm{end}}`$ denotes the end of the blow and $`E_{\mathrm{CO}}`$, $`E_{\mathrm{CO_2}}`$ are the time integrals of the readings. Physically, $`\alpha_{\mathrm{app}}`$ cannot exceed one, yet the data contradict this bound (Figure 5):

- the ratio $`\alpha_{\mathrm{app}}`$ of Eq. (2) lies between 5.46 and 6.53 in all ten heats, with a mean of 5.92 and a coefficient of variation of 6.5%;

- during the main blow, $`y_{\mathrm{CO}} + y_{\mathrm{CO_2}}`$ stays between 49 and 61 and does not exceed 72, which matches the typical composition of converter off-gas in percent by volume.

![Figure 5](B_APMCM_LaTeX/figures/png/fig05_carbon_oxygen_balance.png)

*Figure 5: Carbon–oxygen balance ratio across the ten heats*

The readings are therefore volume fractions (Assumption 4). The cumulative emissions required by Task 2 remain time integrals of the readings; because these integrate fractions rather than flows, later conclusions rely on relative changes rather than on absolute gas volumes. If all blown oxygen leaves the bath as CO and CO$`_2`$, the stable ratio implies an effective diluted flue-gas flow of about 16.9 m$`^3`$/s. Its narrow spread also shows that the measurement chain behaves consistently across heats, which supports a common delay model.

# Foundation: Plug-Flow Arrival-Time Map

All three tasks hinge on one question: which gas reading belongs to which flame frame? The flame reports a bath event at once, whereas the analyzer reports the same event only after the gas has crossed the duct. Here, we answer this question with an arrival-time map indexed by the cumulative oxygen $`V(t)`$.

Under Assumption 1, gas elements leave the hood and cross the duct in order, with little axial back-mixing. A gas element generated at time $`t`$ thus reaches the sampling bend once the gas formed after $`t`$ has filled the duct. By Assumption 2, the gas formed per second is proportional to the oxygen flow $`Q(t)`$, so this volume balance can be written in oxygen units:

``` math
\int_{t}^{t_{\mathrm{arr}}(t)} Q(\xi)\,\mathrm{d}\xi = V\bigl(t_{\mathrm{arr}}(t)\bigr) - V(t) = \Delta V_{\mathrm{pipe}}, \tag{3}
```

where $`\xi`$ is the integration variable and $`\Delta V_{\mathrm{pipe}}`$ is the duct capacity in equivalent cubic meters of blown oxygen. Equation (3) turns $`V(t)`$ into an intrinsic process clock that is valid for any lance-flow trajectory.

When the flow stays near a mean value $`\bar{Q}`$ during transit, Eq. (3) reduces to a pure transport time, and a first-order mixing element with time constant $`T_{\mathrm{mix}}`$ adds its mean lag:

``` math
\left\{
\begin{aligned}
t_{\mathrm{arr}}(t) - t &= \frac{\Delta V_{\mathrm{pipe}}}{\bar{Q}},\\
\tau(Q) &= T_{\mathrm{mix}} + \frac{\Delta V_{\mathrm{pipe}}}{Q}.
\end{aligned}
\right. \tag{4}
```

The second relation predicts that the total delay falls monotonically as the lance flow rises, with an advection part inversely proportional to $`Q`$. The same map serves every later section:

- **Task 2** identifies $`\Delta V_{\mathrm{pipe}}`$ and hence the flow-dependent delay $`\tau(Q)`$;

- **Task 3** pairs each live flame frame at $`t`$ with its future target $`y\bigl(t_{\mathrm{arr}}(t)\bigr)`$ and finds which earlier forecast each incoming probe reading verifies;

- **both tasks** place heats with different blowing rates on a common cumulative-oxygen axis.

Figure 6 illustrates the map: at the ignition flow of 2.35 m$`^3`$/s, the duct takes about twice as long to fill as at the main-blow flow of 5.0 m$`^3`$/s.

![Figure 6](B_APMCM_LaTeX/figures/png/fig06_arrival_time_map.png)

*Figure 6: Plug-flow arrival-time map*

# Task 1: Robust Low-Rank Spectral Reconstruction

Task 1 asks for the removal of outliers and a continuous surface that can be drawn in three dimensions. Three features of the data make both harder than they appear:

- **Scale and flicker.** A heat contains about 2.9 million intensity values, and the flame flickers strongly from frame to frame.

- **Saturation.** A few pixels reach the detector limit, so only a lower bound of their value is known.

- **Independent lines.** Two narrow emission lines vary on their own, apart from the thermal continuum.

In such data, filters that work along time treat the flicker as outliers and ignore the strong correlation between neighboring wavelengths. In contrast, ordinary principal component analysis uses this correlation, but the outliers it should detect also distort it. Our model resolves this conflict by separating a low-rank signal from sparse outliers explicitly and building the continuous surface from the low-rank part.

## Rank-Constrained Robust Low-Rank Model (RLR)

A flame spectrum is a smooth thermal continuum carrying a few emission lines. As the blow proceeds, the temperature and the line intensities change, but the spectral shapes stay within a small family. Consequently, the log-intensity matrix of a heat is nearly low-rank, while spikes and corrupted frames are sparse. RLR exploits this structure in four steps.

**▸ Step 1: Log transform and saturation mask**

On the common grid we set $`X_{t\lambda} = \ln I(t,\lambda)`$ and remove saturated pixels from the observed set, leaving them for the low-rank completion of Step 4. The logarithm converts multiplicative flicker into an additive shift that a single component can absorb.

**▸ Step 2: Low-rank plus sparse decomposition**

We decompose the log-intensity matrix as

``` math
\boldsymbol{X} = \boldsymbol{L} + \boldsymbol{S} + \boldsymbol{N}, \qquad \operatorname{rank}(\boldsymbol{L}) \le r, \tag{5}
```

where $`\boldsymbol{L}`$ holds the physical signal, $`\boldsymbol{S}`$ captures sparse outliers and $`\boldsymbol{N}`$ denotes small background noise. However, classical principal component pursuit \[5\] fails to separate the noise here and returns ranks of 426–446 in every heat. RLR therefore fixes the rank and alternates two projections \[6\]:

``` math
\left\{
\begin{aligned}
  \boldsymbol{L}^{(m)} &= \mathcal{P}_r\!\bigl(\boldsymbol{X}-\boldsymbol{S}^{(m-1)}\bigr), \\
  S^{(m)}_{t\lambda} &= \bigl(X_{t\lambda}-L^{(m)}_{t\lambda}\bigr)\,\mathbb{1}\!\bigl(\lvert X_{t\lambda}-L^{(m)}_{t\lambda}\rvert > 5\sigma_\lambda\bigr),
\end{aligned}
\right. \tag{6}
```

where $`m`$ counts the iterations and $`\mathcal{P}_r(\cdot)`$ is the rank-$`r`$ truncated singular value decomposition. The iteration stops once the outlier support no longer changes.

**▸ Step 3: Outlier rules**

Because the ultraviolet and near-infrared ends carry fewer counts and more noise, we estimate the residual scale $`\sigma_\lambda`$ of Eq. (6) separately at each wavelength by the scaled median absolute deviation:

``` math
\left\{
\begin{aligned}
\sigma_\lambda &= 1.4826\,\operatorname{MAD}_t\bigl(X_{t\lambda}-L_{t\lambda}\bigr),\\
z_{t\lambda} &= \frac{X_{t\lambda}-L_{t\lambda}}{\sigma_\lambda}.
\end{aligned}
\right. \tag{7}
```

Two rules then act on the standardized residuals $`z_{t\lambda}`$:

- **Pixel rule.** A pixel is an outlier if $`\lvert z_{t\lambda}\rvert > 5`$.

- **Frame rule.** Let $`\bar{e}_t`$ be the mean clipped standardized residual of frame $`t`$. The frame is anomalous if its robust $`z`$-score exceeds five:

  ``` math
  Z_t = \frac{\bar{e}_t - \operatorname{med}(\bar{e})}{1.4826\,\operatorname{MAD}(\bar{e})} > 5. \tag{8}
  ```

Within an anomalous frame, we remove only the pixels with $`\lvert z_{t\lambda}\rvert > 2.5`$, so the frame still determines its own low-rank scores. A run of anomalous frames longer than 5 s marks a change of operation, such as the end of the blow, rather than an outlier.

**▸ Step 4: Continuous surface**

After removing the outliers, we complete the matrix with rank $`r`$ and write the continuous surface as

``` math
\hat{I}(t,\lambda) = \exp\Bigl[\mu(\lambda) + \sum_{j=1}^{r} a_j(t)\,\varphi_j(\lambda)\Bigr], \tag{9}
```

where $`\mu`$ is the mean log spectrum, the loadings $`\varphi_j`$ are interpolated by cubic splines and the scores $`a_j`$ by smoothing splines. Equation (9) can be evaluated at any time and wavelength and stays positive by construction. Generalized cross-validation selects the smoothing parameter of $`a_j`$ for the reconstruction; the three-dimensional figures use a stronger smoothing parameter ($`\vartheta = 10^4`$) to display the trend of the blow.

## Model Solution and Results

### Low-Rank Structure and Outlier Detection

Three components suffice for the low-rank part $`\boldsymbol{L}`$ of Eq. (5). They explain at least 99.6% of the log-spectral variance in every heat, 99.8% on average. To select the rank, we hide 10% of the valid pixels of two representative heats and predict them. The hold-out error drops from 0.099 at $`r=1`$ to 0.032 at $`r=3`$ and then rises as additional components start to fit pixel noise, so we use $`r=3`$ for single-heat denoising. With this rank, the pixel and frame rules of Eqs. (7)–(8) flag 0.65–3.6% of the pixels and 33–117 isolated frames per heat.

The two leading components have a clear physical meaning. Writing $`\operatorname{corr}(\cdot,\cdot)`$ for the Pearson correlation across frames:

- **Component 1 measures brightness.** Its score follows the logarithm of the total intensity with $`\lvert\operatorname{corr}\rvert = 1.00`$ in every heat.

- **Component 2 measures color.** Its score is almost independent of brightness ($`\lvert\operatorname{corr}\rvert = 0.03`$) but correlates with the intensity ratio between 800 and 500 nm (0.52 on average) and with the contrast of the potassium line (0.48). Both quantities depend on the flame temperature.

![Figure 7](B_APMCM_LaTeX/figures/png/fig07_rlr_decomposition.png)

*Figure 7: RLR decomposition of Heat 3*

In Heat 3, the decomposition makes this separation visible. Its low-rank part keeps the rise of the flame during ignition, the plateau of the main blow and the decay near the end (Figure 7b). The sparse part, by contrast, concentrates on two narrow bands at 767 nm and 589 nm, the two strongest emission peaks of the mean spectrum (Figure 7c). These lines fluctuate independently of the continuum and may correspond to the potassium doublet (766.5 and 769.9 nm) and the sodium D lines.

Next, injected outliers provide a ground truth for the detector. We add spikes of 5–10 robust standard deviations to 1% of the pixels of Heats 3 and 8 and distort 1% of the frames with Gaussian bumps of 0.2–0.5 in log intensity. Detection quality is scored by

``` math
F_1 = \frac{2\,P_{\mathrm{rec}}\,R_{\mathrm{rec}}}{P_{\mathrm{rec}} + R_{\mathrm{rec}}}, \tag{10}
```

where $`P_{\mathrm{rec}}`$ is the precision (share of flagged items that are true outliers) and $`R_{\mathrm{rec}}`$ the recall (share of true outliers that are flagged). Table 3 compares RLR with a one-dimensional Hampel filter \[7\] in terms of precision, recall and the $`F_1`$ score of Eq. (10).

**Table 3: Detection of injected outliers in Heats 3 and 8**

| **Detector** | **Spike detection Precision** | **Spike detection Recall** | **Spike detection $F_1$** | **Frame $F_1$** | **Log RMSE on corrupted pixels** |
| --- | --- | --- | --- | --- | --- |
| No outlier removal | – | – | – | – | 0.068 |
| Hampel filter | 0.255 | 0.190 | 0.218 | 0.000 | 0.073 |
| **RLR (ours)** | **0.868** | **0.928** | **0.891** | **0.769** | **0.041** |

RLR finds 93% of the spikes with a precision of 87%, whereas the Hampel filter mistakes flicker for spikes and misses most of them. In addition, the Hampel filter cannot recognize distorted frames, because it judges each frame by its total intensity alone. Finally, removing the outliers detected by RLR lowers the reconstruction error on the corrupted pixels from 0.068 to 0.041 (mean of three repetitions).

### Reconstruction Accuracy

We evaluate reconstruction by hiding 10% of the valid pixels and predicting them from the rest, three times in each of the ten heats (Table 4; lower is better).

**Table 4: Hold-out reconstruction error on 10% hidden pixels**

| **Method** | **RMSE (log intensity)** | **Relative error** |
| --- | --- | --- |
| Linear interpolation in time | 0.360 | 26.6% |
| Savitzky–Golay filter in time | 0.401 | 30.8% |
| 2-D Whittaker smoother [8] | 0.157 | 10.6% |
| Low-rank completion without outlier removal | 0.033 | 2.2% |
| **RLR (ours)** | **0.031** | **2.0%** |

The ranking in Table 4 points to one lesson: the correlation across wavelengths is the key to accurate completion. RLR reaches a log error of 0.031, a relative intensity error of 2.0%. Methods that work along time only, such as linear interpolation and Savitzky–Golay filtering, stay above 0.36, and the two-dimensional Whittaker smoother reaches 0.157.

However, whole hidden frames behave differently. In that case every method reaches an error of about 0.36 (RLR: 0.362; linear interpolation: 0.364). This floor reflects the frame-to-frame flicker, whose standard deviation around the trend surface is 0.30–0.71 in log intensity. Because the flicker comes from turbulent combustion and cannot be inferred from neighboring frames, Eq. (9) represents it as a residual around a continuous trend (Assumption 5). Figure 8b shows such a case: a bright anomalous frame at 9.14 min in Heat 9 is flagged and rebuilt from its retained pixels, while the 600-nm series keeps its trend (Figure 8a).

![Figure 8](B_APMCM_LaTeX/figures/png/fig08_outlier_reconstruction.png)

*Figure 8: Outlier detection and reconstruction in Heat 9*

### Continuous 3D Spectral Surfaces

The ten continuous surfaces share one pattern (Figure 9). First, a dark ignition stage of 1–2 min ends with a sharp rise as the main blow starts. Next, a broad plateau follows, with its maximum between 750 and 900 nm. Finally, the intensity declines at the end of the blow. In addition, the 6C heats reach higher intensities than the 6B heats and show more saturation, in line with the different instrument settings identified in Section 3.1. Moreover, the timing of the rise and of the decline matches the stage breakpoints found from the gas data in Section 6.2, so the flame and the gas describe the same process. Appendix A contains the individual spectral surfaces.

![Figure 9](B_APMCM_LaTeX/figures/png/fig09_spectral_surfaces.png)

*Figure 9: Continuous 3D spectral surfaces of the ten heats*

These results complete Task 1 and prepare the two tasks that follow. For Task 2, the rise and decline of the surfaces supply an optical check on the gas stages. For Task 3, the low-rank scores become compact spectral features, and the two emission lines isolated by the sparse part reappear in Section 7.3.3 as the wavelengths that carry most off-gas information.

# Task 2: Oxygen–Gas Relation and Variable Delay

Task 2 contains three questions of increasing depth:

1.  how to recover continuous process curves from the cleaned records;

2.  how the gas depends on the oxygen consumption;

3.  how the flue-gas delay depends on the lance flow.

The first two describe the gas as a function of the blow, whereas the third requires a model of the duct. We answer them in this order, because the stage structure found in (ii) also locates the events used to validate the delay in (iii).

## Continuous Process Curves

The oxygen signals are already clean after Section 3.3: $`Q(t)`$ is the 24-s regression slope of Eq. (1), and $`V(t)`$ is the monotone cubic interpolation of the counter updates. The gas readings need two further cleaning rules:

- **Stuck readings** are runs that stay constant for more than 10 s during the active blow; we find five such runs of 22–94 points.

- **Spikes** are flagged by a Hampel filter applied to the sequence of value updates. A floor equal to the measurement noise keeps the filter conservative, so it flags at most four points per heat.

We then reconstruct the cleaned readings by monotone cubic interpolation followed by a smoothing spline. Hiding 10% of the updates gives a reconstruction error of 0.20 for CO (mean 31.0) and 0.10 for CO$`_2`$ (mean 13.8), both below 1% of the mean. From the continuous curves, the lance flow and the cumulative emissions follow as

``` math
\left\{
\begin{aligned}
Q(t) &= \frac{\mathrm{d}V(t)}{\mathrm{d}t},\\
E_g(t) &= \int_{0}^{t} y_g(\xi)\,\mathrm{d}\xi, \quad g \in \{\mathrm{CO},\,\mathrm{CO_2}\},
\end{aligned}
\right. \tag{11}
```

where the derivative is evaluated by Eq. (1) and the integral by the trapezoidal rule.

![Figure 10](B_APMCM_LaTeX/figures/png/fig10_process_curves_heat03.png)

*Figure 10: Continuous process curves of Heat 3*

The six curves of Heat 3 show the course of a typical blow (Figure 10). The lance flow holds at about 2.4 m$`^3`$/s during ignition, steps up to about 4.8 m$`^3`$/s in the main blow and rises again near the end (panel a). CO$`_2`$ peaks within the first three minutes, whereas CO rises later and stays high until the end of the blow (panels c and d). As a result, the cumulative emissions $`E_g`$ of Eq. (11) grow in opposite orders: the CO$`_2`$ curve rises early and flattens, while the CO curve starts slowly and steepens (panels e and f). The remaining nine process plots are in Appendix A.

## Four-Stage Oxygen–Gas Relationship

Time is a poor coordinate for comparing heats, because the heats blow at different rates. We therefore describe the gas against the blowing progress

``` math
p(t) = \frac{V(t)}{V_{\mathrm{end}}}, \tag{12}
```

where $`V_{\mathrm{end}} = V(t_{\mathrm{end}})`$ is the total oxygen of the heat, so $`p`$ measures how far the blow has advanced. In this coordinate, rank correlations show why a single global trend is insufficient. Averaged over the ten heats, CO correlates with $`V`$ at $`\rho = 0.74`$, whereas CO$`_2`$ correlates at $`\rho = -0.13`$. After a cubic time trend is removed, the CO correlation drops to 0.38, so much of the relation is a stage effect rather than a smooth proportionality. The cumulative emissions correlate with $`V`$ at $`\rho \approx 1.00`$, but only because all three quantities increase with time.

To capture these stages, we fit a piecewise-linear model with three breakpoints to each heat:

``` math
y_{\mathrm{CO}}(V) = \beta_0 + \beta_1 V + \sum_{m=1}^{3} \delta_m\,(V - V_m)_{+}, \tag{13}
```

where $`(x)_+ = \max(x,0)`$ and $`\delta_m`$ is the slope change at breakpoint $`V_m`$. A grid search places $`V_2`$ before 60% and $`V_3`$ after 75% of total oxygen. The fits of Eq. (13) reach $`R^2 = 0.956`$–$`0.997`$, and Table 5 converts the breakpoints $`V_m`$ into blowing progress $`p`$.

**Table 5: Four blowing stages identified from CO versus cumulative oxygen**

| **Stage** | **Progress $p$** | **CO share of CO+CO$_2$** | **CO slope (vol.%/m$^3$)** |
| --- | --- | --- | --- |
| I. Early blow | 0–0.23 ($\pm$0.02) | 9.5–28.9% | 0.012 |
| II. Decarburization ramp-up | 0.23–0.43 ($\pm$0.06) | 51.0–61.3% | 0.055 |
| III. Steady decarburization | 0.43–0.90 ($\pm$0.08) | 72.7–80.6% | $-$0.002 |
| IV. End-of-blow decline | 0.90–1.00 | 57.8–84.7% | $-$0.082 |

The four stages follow converter bath chemistry:

- **Stage I** is CO$`_2`$-dominated: silicon and manganese consume much of the blown oxygen, and the carbon oxidized at low bath temperature leaves mainly as CO$`_2`$.

- **Stage II** begins once the bath heats up: decarburization accelerates and CO rises by 0.055 percentage points per cubic meter of oxygen.

- **Stage III** forms a steady plateau, where CO stays nearly flat and accounts for roughly three quarters of the carbon-bearing off-gas.

- **Stage IV** sets in as carbon is depleted, and CO declines sharply.

![Figure 11](B_APMCM_LaTeX/figures/png/fig11_four_stage_relation.png)

*Figure 11: Four-stage CO and CO$_2$ trajectories against cumulative oxygen*

Furthermore, the same breakpoints recur in every heat (Figure 11) and also govern the cumulative emissions. A piecewise-linear fit of $`E_{\mathrm{CO}}(V)`$ and $`E_{\mathrm{CO_2}}(V)`$ reaches $`R^2 = 0.998`$ on average and gives the lowest AIC in 16 of the 20 heat–gas cases (Table 6). Between the two converter groups, only the Stage III slope differs significantly (Mann–Whitney test, $`p = 0.02`$).

**Table 6: Fits of the cumulative emissions against cumulative oxygen (ten heats)**

| **Model of $E_g(V)$** | **Mean AIC, $E_{\mathrm{CO}}$** | **Mean AIC, $E_{\mathrm{CO_2}}$** | **Lowest AIC (cases)** |
| --- | --- | --- | --- |
| Quadratic | 4624 | 3837 | 0 |
| Logistic | 4242 | 3650 | 4 |
| **Piecewise linear, as in Eq. (13)** | **3953** | **3535** | **16** |

## Plug-Flow Delay Model (PFD)

With the stages located, question (iii) remains: how long does the gas take to cross the duct? Estimating $`\Delta V_{\mathrm{pipe}}`$ in Eq. (3) requires a signal whose shape is common to all heats, so that the shift between each heat and its own oxygen clock can be identified. The oxygen-equivalent gas signal

``` math
y_{\mathrm{ox}}(t) = y_{\mathrm{CO_2}}(t) + 0.5\,y_{\mathrm{CO}}(t) \tag{14}
```

meets this need, because it measures the oxygen bound in the carbon-bearing gas. By the balance of Section 3.4, its time integral is proportional to the oxygen supplied, with a ratio that varies by only 6.5% between heats. In the oxygen coordinate, the ten heats indeed share one trajectory (Figure 12b). PFD describes this trajectory in three steps.

**▸ Step 1: Shifted generation curve**

The gas that reaches the analyzer at cumulative oxygen $`V`$ was generated at $`V^{+} = \max(V-\Delta V_{\mathrm{pipe}},\,0)`$. With the logistic function $`\psi(x) = 1/(1+e^{-x})`$, the generation curve reads

``` math
\left\{
\begin{aligned}
u(V) &= h(V)\left[\eta + (1-\eta)\,\psi\!\left(\frac{V^{+}-V_{\mathrm{m}}}{w_{\mathrm{m}}}\right)\right] \psi\!\left(-\frac{V^{+}-V_{\mathrm{e}}}{w_{\mathrm{e}}}\right),\\
h(V) &= \psi\!\left(\frac{V-\Delta V_{\mathrm{pipe}}}{3.5}\right),
\end{aligned}
\right. \tag{15}
```

where the gate $`h(V)`$ switches the signal on when the first gas arrives. The parameter $`\eta`$ sets the ignition level, the pair $`(V_{\mathrm{m}}, w_{\mathrm{m}})`$ locates the main-blow rise, and $`V_{\mathrm{e}}`$ locates the end-of-blow decline, whose width $`w_{\mathrm{e}}`$ is fixed at 180 m$`^3`$.

**▸ Step 2: Mixing and scaling**

A first-order mixing stage with time constant $`T_{\mathrm{mix}}`$ maps the shifted curve $`u`$ to the modeled response $`\tilde{y}_{\mathrm{ox}}`$:

``` math
T_{\mathrm{mix}}\,\frac{\mathrm{d}\tilde{y}_{\mathrm{ox}}}{\mathrm{d}t} + \tilde{y}_{\mathrm{ox}}(t) = c_k\,u\bigl(V(t)\bigr), \tag{16}
```

where $`c_k`$ is a heat-specific scale factor fitted linearly against the observed $`y_{\mathrm{ox}}(t)`$ of Eq. (14).

**▸ Step 3: Estimation**

We choose the five shared parameters to minimize the mean of $`1-R^2`$ over the heats. L-BFGS-B \[9\] starts from three distant points; because the parameters differ by four orders of magnitude, we first rescale them to unit size. Three checks accompany the fit:

- **Mixing constant.** We fix $`T_{\mathrm{mix}}`$ at 5 s, because fits with 2, 5 and 10 s reach the same $`R^2`$ (0.9754–0.9760).

- **Uncertainty.** The interval of $`\Delta V_{\mathrm{pipe}}`$ comes from 250 bootstrap resamples of whole heats \[10\], each refitting all five parameters.

- **Synthetic recovery.** Data generated with $`\Delta V_{\mathrm{pipe}} = 135`$ m$`^3`$ plus noise, fitted from blind starting points of 45 and 210 m$`^3`$, return 135.3 m$`^3`$.

## Model Solution and Results

### Duct Volume and the Delay Curve

Fitting Eqs. (15)–(16) to all ten heats gives $`\Delta V_{\mathrm{pipe}} = 127.1`$ m$`^3`$ with a 95% bootstrap interval of 123.4–132.6 m$`^3`$ and a global $`R^2`$ of 0.976. The estimate is stable: calibrating it ten times, each time without one heat, gives 127.1 $`\pm`$ 0.9 m$`^3`$ (Figure 12c). Substituting it into Eq. (4) yields the delay law

``` math
\tau(Q) = 5 + \frac{127.1}{Q}\ \mathrm{s}, \tag{17}
```

which Table 7 evaluates at typical lance flows.

**Table 7: Flue-gas delay at typical lance flows from Eq. (17)**

| **$Q$ (m$^3$/s)** | 2.35 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 |
| --- | --- | --- | --- | --- | --- | --- |
| $\tau$ (s) | 59.1 | 47.4 | 36.8 | **30.4** | 26.2 | 23.2 |
| 95% interval (s) | 57.5–61.4 | 46.1–49.2 | 35.8–38.2 | 29.7–31.5 | 25.6–27.1 | 22.6–23.9 |

In practice, Eq. (17) is simple enough to apply on the shop floor. In the main blow of Heat 3, for example, the lance flow of about 4.8 m$`^3`$/s (Figure 10a) gives $`\tau = 5 + \tfrac{127.1}{4.8} \approx 31.5`$ s, of which 26.5 s is transport and 5 s is mixing. More generally, the delay roughly halves from ignition (59 s at 2.35 m$`^3`$/s) to the main blow (30 s at 5 m$`^3`$/s). Doubling the flow from 3 to 6 m$`^3`$/s shortens the delay by 21 s, and fitting the 6B and 6C groups separately changes the transport time by at most 0.2 s.

![Figure 12](B_APMCM_LaTeX/figures/png/fig12_plug_flow_delay.png)

*Figure 12: Plug-flow delay model and its stability*

### Validation by Main-Blow Onset Events

The value of $`\Delta V_{\mathrm{pipe}}`$ is anchored mainly by the arrival of the first gas after ignition. Because ignition itself takes some time, we check the model independently at the onset of the main blow. When the lance flow first exceeds 3.5 m$`^3`$/s, the oxygen-equivalent signal crosses 13 vol.% after 28–45.5 s in the ten heats, with a median of 34.5 s (Figure 12a, diamonds). These event times include the build-up of decarburization, so they bound the transport delay from above. For the mean flows of 4.4–6.6 m$`^3`$/s over these intervals, Eq. (17) stays below this bound, as expected. A regression of all twenty ignition and main-blow events on $`Q^{-1}`$ reaches $`R^2 = 0.74`$.

### Model-Free Check by Windowed Cross-Correlation

Finally, a third check needs no transport model at all. Cross-correlating the first spectral component with CO over 120-s windows yields 44 windows with a distinct peak. Their delay decreases as the window-mean flow increases (Spearman $`\rho = -0.75`$, $`p = 3.4\times10^{-9}`$; Figure 13). Grouped by flow, the median delays are:

- 89 s below 4.5 m$`^3`$/s (three windows) and 63 s at 4.5–5.0 m$`^3`$/s;

- 31 s at 5.0–5.5 m$`^3`$/s and 14.5 s above 5.5 m$`^3`$/s.

Because window time correlates only weakly with flow ($`\rho = -0.12`$), this decline is not a stage artifact.

![Figure 13](B_APMCM_LaTeX/figures/png/fig13_windowed_delay_vs_flow.png)

*Figure 13: Windowed cross-correlation delay versus lance flow*

Table 8 brings the independent estimates together. Notably, the windowed estimates fall faster with the flow than $`Q^{-1}`$ does, which suggests that the duct volume is not the only factor; a higher flow may also enhance mixing and post-combustion in the hood. In the main-blow range, the 24–34 s given by Eq. (17) stay below both event-based upper bounds and agree with the constant delay of 31 s that maximizes spectral predictability. Equation (17) is therefore adopted as the delay model for Task 3, and Section 8 tests a $`\pm`$<!-- -->10% error in $`\Delta V_{\mathrm{pipe}}`$.

**Table 8: Delay estimates from independent methods**

| **Method** | **Flow (m$^3$/s)** | **Delay (s)** |
| --- | --- | --- |
| PFD, Eq. (17) | 5.0 | 30.4 (29.7–31.5) |
| Main-blow onset events (upper bound) | 4.4–6.6 | median 34.5 (28–45.5) |
| First gas after ignition (upper bound) | 2.35 | median 49.8 |
| Windowed cross-correlation, 44 windows | 3.2–5.7 | median 40.5 |
| Constant delay maximizing spectral predictability | full blow | 31 |

Task 2 therefore hands two results to the real-time predictor. The stage breakpoints explain why the blowing progress $`p(t)`$ is an informative feature. The delay law of Eq. (17) fixes the target that the flame must anticipate, about 59 s ahead at ignition and about 30 s ahead in the main blow.

# Task 3: Real-Time Off-Gas Prediction

Task 3 combines the low-rank spectral structure of Section 5 with the delay model of Section 6. Four features set it apart from an ordinary regression:

1.  **Delayed target.** The flame at time $`t`$ must be matched with the gas that the analyzer reports $`\tau`$ seconds later.

2.  **Few heats.** Only ten heats are available, and a model learned on one heat fails on another.

3.  **Combination.** The problem requires the heat-wise models to be combined.

4.  **Causality.** A real-time model may use only past data, and its evaluation must keep the test heat out of every tuning step.

The Dual-Modal Soft Sensor (DSS) answers them in turn: the delay-aligned target of Section 7.1 handles (i), Steps 1–2 of Section 7.2 handle (ii) and (iii), and Steps 3–5 enforce (iv).

## Prediction Target and Causal Features

At time $`t`$, the flame reflects the bath state at $`t`$, whereas the analyzer reports the corresponding gas only at $`t_{\mathrm{arr}}(t)`$. The real-time target is thus the delay-aligned reading $`y\bigl(t_{\mathrm{arr}}(t)\bigr)`$ from Eq. (3), so every prediction is available roughly 25–30 s before the analyzer measures it. All features use measurements up to time $`t`$ only and come from three sources.

**▸ Spectral scores**

We first trim the noisy edges of each frame: we subtract the ultraviolet dark baseline below 385 nm, smooth the spectrum along wavelength and resample it onto 127 points between 380 and 1010 nm.

RLR serves the offline analysis of Task 1, where saturated pixels are simply filled. However, an online predictor must also respect that a saturated pixel lies above the detector limit. We therefore clean the training spectra with a censoring-aware variant of the same low-rank idea. It applies a soft-thresholded rank-12 SVD to the log spectra, keeps every filled saturated pixel at or above the saturation level and then smooths along wavelength (Appendix B).

Next, pooling the cleaned spectra of all training heats and both converters yields an eight-dimensional basis. It is wider than the three components of a single heat, because it must also cover the differences between heats and converters. Projecting each new frame onto this basis, with saturated pixels excluded, compresses 127 correlated channels into eight scores.

**▸ Physical descriptors**

In addition, three descriptors complement the scores: the spectral centroid, the spectral entropy and a Wien color temperature $`T_{\mathrm{c}}(t)`$. We fit the color temperature over three line-free continuum windows (480–575, 610–750 and 785–960 nm) through Wien’s law,

``` math
\ln\!\bigl(I(t,\lambda)\,\lambda^{5}\bigr) = a_0(t) - \frac{c_2}{T_{\mathrm{c}}(t)}\cdot\frac{1}{\lambda}, \tag{18}
```

where $`a_0(t)`$ is a frame-wise intercept and $`c_2 = 14{,}388`$ μm$`\cdot`$K is the second radiation constant.

**▸ Multi-scale causal smoothing and process features**

To suppress rapid flicker while keeping trends of different lengths, we smooth each descriptor $`f(t)`$ causally by exponential moving averages with time scales $`\tau_{\mathrm{ema}}`$ of 5, 25, 80 and 200 s:

``` math
\left\{
\begin{aligned}
\bar{f}_{\gamma}(t) &= \gamma\,f(t) + (1-\gamma)\,\bar{f}_{\gamma}(t-\Delta t),\\
\gamma &= 1 - \exp\!\left(-\frac{\Delta t}{\tau_{\mathrm{ema}}}\right),
\end{aligned}
\right. \tag{19}
```

where $`\Delta t`$ is the sampling step. The process features $`V(t)`$, $`Q(t)`$ and the blowing progress $`p(t)`$ of Eq. (12) complete the feature vector $`\boldsymbol{x}(t)`$.

## Dual-Modal Soft Sensor (DSS)

The DSS turns these features into a combined, self-correcting forecast in five steps.

**▸ Step 1: Linear-tree predictor**

Pure tree ensembles cannot extrapolate beyond the training range. This matters for Heat 1, whose CO reading is the highest of all heats between 30% and 65% of total oxygen and peaks at 59 vol.% near mid-blow. The predictor therefore adds gradient-boosted residual trees \[11\] to a ridge linear head on bounded features $`\boldsymbol{x}_{\mathrm{lin}}`$:

``` math
\hat{y}(t) = \hat{\boldsymbol{\theta}}^{\top}\boldsymbol{x}_{\mathrm{lin}}(t) + f_{\mathrm{GBDT}}\bigl(\boldsymbol{x}(t)\bigr), \tag{20}
```

where the linear term $`\hat{\boldsymbol{\theta}}^{\top}\boldsymbol{x}_{\mathrm{lin}}`$ captures global trends and $`f_{\mathrm{GBDT}}`$ fits the remaining nonlinear structure.

**▸ Step 2: Model combination**

Models trained on a single heat do not transfer: across all off-diagonal pairs, the median $`R^2`$ is $`-`$<!-- -->0.02 and 52% of the pairs are negative. Instead of selecting one heat, we combine all training heats. Three schemes meet the combination requirement:

- **pooling** all training heats;

- **hard grouping** by converter or by cluster;

- **soft gating** by similarity to the test heat.

For soft gating, let $`\boldsymbol{d}_j`$ be a fingerprint of heat $`j`$ computed from its first 60 s: the mean normalized spectrum, the mean Task 1 scores, the mean flow and the mean log total intensity. Training heat $`j`$ then receives the sample weight

``` math
\left\{
\begin{aligned}
w_j &= 0.55 + 0.45\,M\,\pi_j,\\
\pi_j &\propto \exp\!\left(-0.65\,\frac{\lVert\boldsymbol{d}_j-\boldsymbol{d}_{\mathrm{test}}\rVert^2}{\operatorname{med}_i\lVert\boldsymbol{d}_i-\boldsymbol{d}_{\mathrm{test}}\rVert^2} + 0.55\,\mathbb{1}_{\text{same group}}\right),
\end{aligned}
\right. \tag{21}
```

where $`M`$ is the number of training heats and $`\sum_j \pi_j = 1`$. The constant term of $`w_j`$ keeps information from every heat, while the similarity term emphasizes heats with comparable ignition profiles. Because the fingerprint uses only the first 60 s, the weights are fixed one minute after ignition, before the main decarburization starts, and use no later data.

**▸ Step 3: Leakage-free validation**

An outer leave-one-heat-out (LOHO) loop predicts each of the ten heats with a model trained strictly without it. We report accuracy as the coefficient of determination of the held-out heat $`k`$,

``` math
R^2_k = 1 - \frac{\sum_t \bigl(y_k(t) - \hat{y}_k(t)\bigr)^2}{\sum_t \bigl(y_k(t) - \bar{y}_k\bigr)^2}, \tag{22}
```

averaged over the ten heats. To prevent leakage, we recalibrate every data-driven quantity, including the cross-heat spectral basis and $`\Delta V_{\mathrm{pipe}}`$, inside each fold, and an inner eight-versus-one loop selects the correction gain and the interval width. Two automated tests confirm the isolation: corrupting future frames of a heat leaves all earlier predictions unchanged, and corrupting the test heat leaves all trained quantities unchanged.

**▸ Step 4: Smith-type correction**

A probe reading that arrives at time $`t`$ verifies the earlier prediction made at $`t_{\mathrm{arr}}^{-1}(t)`$, as in the Smith predictor for dead-time systems \[12\]. The verified error $`e_n`$ updates a smoothed bias term that corrects the current prediction:

``` math
\left\{
\begin{aligned}
b_n &= \nu\,e_n + (1-\nu)\,b_{n-1},\\
\hat{y}_{\mathrm{c}}(t) &= \hat{y}(t) + \kappa\,b_n,
\end{aligned}
\right. \tag{23}
```

where $`n`$ indexes the latest probe arrival up to time $`t`$, $`\nu`$ is a smoothing factor and $`\kappa`$ is the gain selected in the inner loop. With a probe interval $`N_{\mathrm{p}}`$, the bias changes only when a new reading arrives.

**▸ Step 5: Prediction interval**

Split conformal prediction \[13\] scales the inner-loop residuals by a local spread estimate $`\hat{s}(t)`$ and forms a locally adaptive 90% interval,

``` math
\mathcal{C}_{0.90}(t) = \Bigl[\max\bigl(0,\,\hat{y}(t) - \hat{q}_{0.90}\,\hat{s}(t)\bigr),\;\; \hat{y}(t) + \hat{q}_{0.90}\,\hat{s}(t)\Bigr], \tag{24}
```

where $`\hat{q}_{0.90}`$ is the empirical 90% quantile of the normalized inner-loop absolute residuals. Algorithm 1 summarizes how the five steps run online.

**Algorithm 1: Online DSS prediction for one heat**

> **Require:** spectral basis, predictor of Eq. (20) and weights of Eq. (21) trained without the current heat; $\Delta V_{\mathrm{pipe}}$
> 1. **for** each new frame at time $t$ **do**
> 2. &nbsp;&nbsp;project the trimmed spectrum onto the basis and update the descriptors of Eqs. (18)–(19)
> 3. &nbsp;&nbsp;predict $\hat{y}(t)$ by Eq. (20) for the analyzer time $t_{\mathrm{arr}}(t)$ given by Eq. (3)
> 4. &nbsp;&nbsp;**if** a probe reading $y(t)$ arrives **then**
> 5. &nbsp;&nbsp;&nbsp;&nbsp;find the frame $t' = t_{\mathrm{arr}}^{-1}(t)$ whose forecast it verifies and set $e_n = y(t) - \hat{y}(t')$
> 6. &nbsp;&nbsp;&nbsp;&nbsp;update the bias $b_n$ by Eq. (23)
> 7. &nbsp;&nbsp;**end if**
> 8. &nbsp;&nbsp;**output** $\hat{y}_{\mathrm{c}}(t) = \hat{y}(t) + g\,b_n$ and the interval $\mathcal{C}_{0.90}(t)$ of Eq. (24)
> 9. **end for**

## Model Solution and Results

### Ablation and Model Combination

Table 9 compares the model variants under LOHO by the mean $`R^2`$ of Eq. (22) and the RMSE; higher $`R^2`$ and lower RMSE are better. Three conclusions emerge from the ablation.

**Table 9: Leave-one-heat-out performance (mean over ten heats; RMSE in vol.%)**

| **Model** | **CO $R^2$** | **CO RMSE** | **CO$_2$ $R^2$** | **CO$_2$ RMSE** |
| --- | --- | --- | --- | --- |
| *Without probe readings* |  |  |  |  |
| Process features only | 0.860 | 6.46 | 0.669 | 2.46 |
| Spectra + process, unaligned | 0.801 | 7.65 | 0.327 | 3.41 |
| Spectra + process, aligned and pooled | 0.881 | 6.01 | 0.663 | 2.44 |
| Grouped by converter (6B/6C) | 0.757 | 7.73 | 0.593 | 2.69 |
| **DSS, soft-gated** | **0.873** | **6.18** | **0.658** | **2.45** |
| *With probe correction (share of readings saved)* |  |  |  |  |
| DSS + Smith, $N_{\mathrm{p}}$ = 120 s (99.6%) | 0.908 | 5.28 | 0.695 | 2.31 |
| DSS + Smith, $N_{\mathrm{p}}$ = 60 s (99.2%) | 0.920 | 4.93 | 0.726 | 2.19 |
| DSS + Smith, continuous (0%) | **0.949** | **3.85** | **0.819** | **1.74** |
| Lagged analyzer reading, continuous (0%) | 0.916 | 4.87 | 0.538 | 2.86 |

- **Delay alignment is essential.** Without it, spectra plus process features predict the delay-aligned CO$`_2`$ at a mean $`R^2`$ of only 0.33; aligning the targets raises it to 0.66.

- **Combining heats beats grouping them.** Pooling and soft gating reach comparable accuracy (CO: 0.881 versus 0.873), whereas hard grouping degrades it, because each group keeps only three to five training heats.

- **Soft gating is the preferred base.** It closely matches pooling on all ten heats while providing an explicit heat-combination mechanism and a unified base for the Smith correction, so it serves as our zero-probe DSS.

The process features alone already explain much of the CO variation, because the blowing progress determines the stage. Nevertheless, the spectra add information within each stage, as Table 10 shows by splitting the error into three operating regimes:

- **near the stage breakpoints** ($`\pm`$<!-- -->30 s), the DSS lowers the CO error from 8.02 to 7.55;

- **in the steady stages**, it improves both gases (CO: 5.75 to 5.47; CO$`_2`$: 2.21 to 2.06);

- **in the 10% of time with the fastest flow changes**, its error exceeds that of the process-only model, because the flame responds to a flow change at once, whereas the gas follows with a lag.

**Table 10: RMSE of the process-only model and the DSS in three operating regimes**

| **Regime** | **CO RMSE (vol.%) Process only** | **CO RMSE (vol.%) DSS** | **CO$_2$ RMSE (vol.%) Process only** | **CO$_2$ RMSE (vol.%) DSS** |
| --- | --- | --- | --- | --- |
| Stage breakpoints ($\pm$30 s) | 8.02 | **7.55** | **2.90** | 3.03 |
| Steady stages | 5.75 | **5.47** | 2.21 | **2.06** |
| Fastest 10% of flow changes | **6.34** | 6.99 | **2.50** | 2.83 |

### Generalization to All Ten Heats

The zero-probe DSS tracks ignition, decarburization ramp-up and the end-of-blow decline in every heat (Figure 14). Its CO $`R^2`$ exceeds 0.85 in seven heats and spans 0.67 to 0.97 overall. CO$`_2`$ accuracy is lower in Heats 5 (0.33), 1 (0.39) and 9 (0.50). Two causes stand out: Heat 1 has a higher CO reading than every other heat in the first half of the main blow, while Heat 5 combines the coarser 1-s sampling with the highest saturation rate. Table 11 lists the heat-wise accuracy behind these means.

**Table 11: Leave-one-heat-out $R^2$ of each heat**

| **Gas** | **Model** | **H1** | **H2** | **H3** | **H4** | **H5** | **H6** | **H7** | **H8** | **H9** | **H10** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CO | zero probe | 0.67 | 0.78 | 0.81 | 0.94 | 0.90 | 0.96 | 0.86 | 0.96 | 0.97 | 0.89 |
|  | Smith, 120 s | 0.74 | 0.90 | 0.92 | 0.95 | 0.92 | 0.95 | 0.87 | 0.97 | 0.96 | 0.92 |
|  | Smith, continuous | 0.90 | 0.96 | 0.97 | 0.98 | 0.95 | 0.97 | 0.86 | 0.98 | 0.98 | 0.95 |
| CO$_2$ | zero probe | 0.39 | 0.76 | 0.81 | 0.69 | 0.33 | 0.81 | 0.70 | 0.87 | 0.50 | 0.73 |
|  | Smith, 120 s | 0.37 | 0.75 | 0.78 | 0.72 | 0.26 | 0.84 | 0.77 | 0.90 | 0.84 | 0.73 |
|  | Smith, continuous | 0.73 | 0.92 | 0.91 | 0.92 | 0.50 | 0.84 | 0.79 | 0.87 | 0.91 | 0.79 |

Probe correction helps most where the zero-probe model is weakest. A reading every 120 s lifts the CO $`R^2`$ of Heat 2 from 0.78 to 0.90 and the CO$`_2`$ $`R^2`$ of Heat 9 from 0.50 to 0.84. Heat 5 remains the hardest case for CO$`_2`$ even under continuous correction (0.50), which again points to its coarser sampling rather than to the model.

![Figure 14](B_APMCM_LaTeX/figures/png/fig14_loho_predictions.png)

*Figure 14: Zero-probe DSS predictions with 90% conformal intervals*

Finally, the conformal intervals of Eq. (24) perform as designed. Without probe readings, the 90% intervals have a mean half-width of 10.1 for CO and cover 87.0% of the readings. Coverage drops to 62% in the two heats with the highest CO readings (Heats 1 and 3, shaded in Figure 14) and reaches 76–100% in the remaining heats. Under continuous correction, the half-width narrows to 5.7, and coverage reaches 89.8% for both CO and CO$`_2`$, close to the nominal level.

### Reducing Probe Usage

With the DSS, the probe becomes an occasional calibrator. As the probe interval grows, the DSS degrades only slowly, whereas the held lagged reading collapses (Figure 15b):

- with one reading every 120 s, the corrected predictions reach a CO $`R^2`$ of 0.908 and a CO$`_2`$ $`R^2`$ of 0.695, whereas holding the last lagged reading yields only 0.593 for CO and $`-`$<!-- -->1.04 for CO$`_2`$, worse than predicting the heat mean;

- sampling every 60 s saves 99.2% of the readings and keeps the CO $`R^2`$ at 0.920, and sampling every 30 s saves 98.3% and reaches 0.934;

- even under continuous sampling, the corrected prediction beats the lagged reading (0.949 versus 0.916 for CO), because it compensates for the flue-gas delay of about 30 s.

![Figure 15](B_APMCM_LaTeX/figures/png/fig15_transfer_probe_vip.png)

*Figure 15: Cross-heat transfer, probe-saving trade-off and wavelength importance*

Figure 15 completes the picture. Panel (a) maps the poor single-heat transfer that motivated model combination in Section 7.2, and panel (c) uses a partial least squares analysis to show where the spectral information lies. The highest-importance wavelengths lie at 765–770 nm and 590 nm, the potassium and sodium lines isolated in Task 1, followed by the 730–825 nm continuum. The same atomic emission lines thus separate sparse outliers in Task 1 and carry off-gas information in Task 3.

In summary, the four requirements listed at the start of this section are met. Delay alignment raises the CO$`_2`$ $`R^2`$ from 0.33 to 0.66, soft gating combines ten heats without losing accuracy, and the causal design keeps every prediction about 30 s ahead of the analyzer.

# Sensitivity Analysis

The main conclusions rest on a handful of parameters. We perturb each in turn and judge it by the quantity it could change. Figure 16 plots the three most influential parameters, one per task, and Table 12 lists the remaining checks.

- **Task 1.** A stricter threshold removes fewer pixels but leaves the number of anomalous frames unchanged. The hold-out error has a clear minimum at $`r = 3`$, and ranks from 3 to 6 stay within 0.01 of it (Figure 16a). In short, the reconstruction is insensitive to both the outlier threshold and the rank.

- **Task 2.** The mixing constant and the duct volume trade off against each other (Figure 16b). Fixing $`T_{\mathrm{mix}}`$ at 2, 5 and 10 s gives $`\Delta V_{\mathrm{pipe}}`$ = 131.9, 127.1 and 122.0 m$`^3`$, so the total delay at 4.5 m$`^3`$/s is 31.3, 33.3 and 37.1 s and varies by less than 6 s. Table 12 adds that the two converter groups share one duct model and that the time step of Heat 5 has a negligible effect.

- **Task 3.** This is the most critical check, because the delay defines the prediction target. We perturb the duct volume by $`\pm`$<!-- -->10% during both training and Smith correction, while the evaluation keeps the calibrated target. Zero-probe accuracy shifts by at most 0.003 for both gases, and corrected CO accuracy likewise stays within 0.003 (Figure 16c).

**Table 12: Further sensitivity checks**

| **Task** | **Parameter** | **Values tested** | **Effect on the result** |
| --- | --- | --- | --- |
| 1 | Outlier threshold | 4$\sigma$, 5$\sigma$, 6$\sigma$ | mean flagged pixels 2.5%, 2.2%, 2.1% |
| 2 | Time step of Heat 5 | 1 s, 0.5 s | transport time changes by $<$ 0.5 s |
| 2 | Converter group | 6B, 6C | transport time differs by $\le$ 0.2 s |
| 3 | Probe interval $N_{\mathrm{p}}$ | 15–120 s | CO $R^2$ 0.943–0.908 |

![Figure 16](B_APMCM_LaTeX/figures/png/fig16_sensitivity.png)

*Figure 16: Sensitivity of the three tasks to their key parameters*

However, one asymmetry deserves attention. With Smith correction at $`N_{\mathrm{p}} = 60`$ s, the CO$`_2`$ $`R^2`$ rises from 0.706 to 0.755 as the assumed duct volume grows by 20% (from $`-`$<!-- -->10% to $`+`$<!-- -->10%). This agrees with the spectral-predictability criterion, whose predictability-maximizing constant lag is 72 s for CO$`_2`$ versus 31 s for CO. Both results suggest that the CO$`_2`$ reading follows the flame more slowly than the CO reading, although the present data do not identify the cause.

# Model Evaluation and Further Discussion

## Strengths

- **Data consistency first.** Before fitting any model, we adopt the corrected Attachment 1, establish the 1-s step of Heat 5, suppress the oxygen-counter beat and show that the gas readings are volume fractions.

- **One low-rank structure for cleaning and continuity.** The same three components detect outliers, fill saturated pixels and build continuous surfaces, and injection tests verify each step ($`F_1`$ = 0.89, 2.0% error).

- **Physically grounded delay.** PFD derives the flow dependence from plug-flow transport. Its main-blow delay agrees with the independent constant-delay estimate, stays below the event-based upper bounds and matches the negative delay–flow trend of the windowed cross-correlation.

- **Causal, leakage-free validation.** We recalibrate every learned parameter within each LOHO fold, and two automated tests confirm that the test heat enters no tuning step.

## Weaknesses

- **Only ten heats.** Heats 1 and 3 have the highest CO readings of the ten heats, so the zero-probe model extrapolates when either is held out, and coverage falls to 62%. Additional heats, particularly high-carbon blows, would widen the training envelope.

- **Narrow main-blow flow range.** Median lance flows cluster between 4.6 and 5.1 m$`^3`$/s, so the delay–flow identification rests on modest flow variations. Without deliberate flow steps, $`T_{\mathrm{mix}}`$ cannot be separated from $`\Delta V_{\mathrm{pipe}}`$.

- **Undocumented gas units.** Assumption 4 relies on the carbon–oxygen balance rather than on instrument manuals, so the absolute flue-gas volume remains unverified until analyzer calibration records become available.

## Further Discussion

Based on these weaknesses, several extensions follow. Additional heats with deliberate lance-flow steps would separate $`T_{\mathrm{mix}}`$ from $`\Delta V_{\mathrm{pipe}}`$ and test the steeper delay–flow law suggested by the windowed estimates. In addition, radiometric calibration of the spectrometer would convert the color temperature of Eq. (18) into an absolute flame temperature. Finally, pairing the predicted CO with the Stage IV decline could provide an early endpoint indicator for decarburization.

The framework should transfer to other converters with little effort. Equation (3) requires only the cumulative oxygen and one calibrated duct volume, and the cross-heat spectral basis can be re-estimated from a handful of heats. The similarity weights of Eq. (21) then let each new heat borrow strength from comparable past blows.

# Conclusions

We develop a delay-aware framework that fuses real-time flame spectra with delayed flue-gas readings in converter steelmaking. Data diagnosis comes first: it adopts the corrected Attachment 1, establishes the time step of Heat 5, removes the oxygen-counter beat and identifies the gas readings as volume fractions.

**Task 1.** The Rank-Constrained Robust Low-Rank model decomposes each log spectrum into three physical components and sparse outliers. It detects injected spikes with an $`F_1`$ score of 0.89, reconstructs held-out pixels within a 2.0% relative error and generates continuous spectral surfaces for all ten heats.

**Task 2.** The reconstructed process signals reveal four blowing stages with breakpoints at 23%, 43% and 90% of total oxygen. The Plug-Flow Delay model calibrates a duct volume of 127.1 m$`^3`$, so the delay drops from 47.4 s at 3 m$`^3`$/s to 30.4 s at 5 m$`^3`$/s. Two independent checks confirm that the delay decreases with flow.

**Task 3.** The Dual-Modal Soft Sensor combines heat-level models through causal similarity weighting. Without probe readings, it predicts delay-aligned CO and CO$`_2`$ at mean $`R^2`$ values of 0.873 and 0.658 across all ten heats; one probe reading every 120 s raises them to 0.908 and 0.695. Flame spectra can thus replace most probe readings while delivering off-gas information roughly 30 s earlier. The remaining errors concentrate in the fastest flow changes and in Heats 1 and 3, whose CO readings exceed those of the other heats.

**Recommendations for plant operation.** The results translate into three concrete steps:

1.  **Sample the probe every 60–120 s.** This keeps the CO $`R^2`$ at 0.908–0.920 while saving over 99% of the readings; the Smith correction removes the slow bias of a flame-only model.

2.  **Read the delay from Eq. (17) instead of a fixed lag.** The delay falls from about 59 s at ignition to 30 s in the main blow; recalibrate the duct volume whenever the hood or duct changes.

3.  **Treat repeated misses of the prediction interval as a warning.** When probe readings keep falling outside the 90% interval, the heat lies outside the training experience, as Heats 1 and 3 do, and the probe should be sampled at once.

# References

\[1\] Khaksar Ghalati, M., Zhang, J., El-Fallah, G. M. A. M., Nenchev, B., and Dong, H., Toward learning steelmaking—A review on machine learning for basic oxygen furnace process \[J\], *Materials Genome Engineering Advances*, 2023, 1(1), e6.

\[2\] Chang, J., Wang, J., Wang, Z., Shan, S., and Liu, C., Analysis of converter combustion flame spectrum big data sets based on HHT \[J\], *Complexity*, 2018, 2018, Article 8682725.

\[3\] Griesing-Scheiwe, F., Shardt, Y. A. W., Pérez-Zúñiga, G., and Yang, X., Soft sensor design for variable time delay and variable sampling time \[J\], *Journal of Process Control*, 2020, 92, 310–318.

\[4\] Levenspiel, O., *Chemical Reaction Engineering* (3rd ed.) \[M\], New York: John Wiley & Sons, 1999, pp. 294–299.

\[5\] Candès, E. J., Li, X., Ma, Y., and Wright, J., Robust principal component analysis? \[J\], *Journal of the ACM*, 2011, 58(3), 11:1–11:37.

\[6\] Zhou, T., and Tao, D., GoDec: Randomized low-rank & sparse matrix decomposition in noisy case \[C\], *Proceedings of the 28th International Conference on Machine Learning*, 2011, pp. 33–40.

\[7\] Hampel, F. R., The influence curve and its role in robust estimation \[J\], *Journal of the American Statistical Association*, 1974, 69(346), 383–393.

\[8\] Eilers, P. H. C., A perfect smoother \[J\], *Analytical Chemistry*, 2003, 75(14), 3631–3636.

\[9\] Byrd, R. H., Lu, P., Nocedal, J., and Zhu, C., A limited memory algorithm for bound constrained optimization \[J\], *SIAM Journal on Scientific Computing*, 1995, 16(5), 1190–1208.

\[10\] Efron, B., and Tibshirani, R. J., *An Introduction to the Bootstrap* \[M\], New York: Chapman & Hall, 1993, pp. 46–49.

\[11\] Chen, T., and Guestrin, C., XGBoost: A scalable tree boosting system \[C\], *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

\[12\] Smith, O. J. M., Closer control of loops with dead time \[J\], *Chemical Engineering Progress*, 1957, 53(5), 217–219.

\[13\] Vovk, V., Gammerman, A., and Shafer, G., *Algorithmic Learning in a Random World* \[M\], New York: Springer, 2005, pp. 97–130.

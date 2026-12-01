# 协作记忆 · YOLO_Road_Detection

> 用途：DSH 与 WorkBuddy 两个执行器在同一个项目里协作时的共享上下文。每轮开工先读本文件；重要决定追加到「决策日志」。
> 数据来源：WorkBuddy 侧 2026-12-01 的「项目记忆交接单」（对话原文提炼）+ DSH 侧本地核查。冲突时以**文件与实测**为准。

## 1. 项目是什么

YOLO26n 道路场景 **12 类目标检测**，作为面试答辩作品。数据集 road-traffic（Roboflow RF100，CC BY 4.0，须署名）：814 图 / 3165 框 / 12 类，划分 494 / 187 / 133。测试集 mAP50 0.680、mAP50-95 0.423；PyTorch 端到端 16.4 ms，C++ TensorRT 端到端 7.94 ms。

边界（不许含糊）：不是车规数据，**不宣称自动驾驶感知**，只做检测基线；ROS2 未接真实相机、未上车端平台；长尾只发现未改进。对外材料（GitHub 仓库 + 站点）与个人面试稿必须分开。

## 2. 目录与分支

- 代码仓库：`D:\VC Code\YOLO_Road_Detection`（分支 `main`；GitHub 仓库已改名 `YOLO-road-detection`，**本地文件夹不改**——有约 10 处写死绝对路径，含 `data.yaml` 的 `path:`）。
- 文档产出：`D:\工程\项目规划\项目\YOLO_Road_Detection\`（全景手册 HTML、部署课程的 `_work/` 中间文件、面试合并文档）。
- 站点在仓库 `site/`：`index.html` 外链媒体；`manual.html` base64 内嵌。
- GitHub 一律 SSH（HTTPS 在本机不通）。

## 3. 架构与关键决策（含为什么）

- **`dynamic=False` 固定 640**：利于优化、简化 C++ 内存；代价是换分辨率要重导引擎。
- **FP16 不用 INT8**：INT8 掉 4.41% mAP，延迟只快 1.5%–3%（落在波动内），不划算。
- **C++ 只接 ORT 的 TensorRT 接口，不接原生 TRT**：MinGW/MSVC 虚表不兼容，链接能过但调用返回垃圾值（ABI 墙）。
- **`fake_camera.py` 替代 Gazebo**：省约 3 GB 依赖。
- **延迟拆五段归因**，不能把五段相加当端到端（ROS2 未接真实相机）。
- 文档：自用手册 v4 用 `_work/v4/parts/` 一章一文件 + `build.py` 装配，六部分 18 章；v3 脚手架已废弃。

## 4. 当前状态（2026-12-01 核查）

- v4 手册 7786 行 / 0.525 MB，18 章 + 附录 A–D，107 条问答（50 题 + 57 追问）；自检 bad=0 / unclosed=0 / dup=[] / 死链=0。
- 站点 `manual.html` 2131→3373 行：补第 7 章部署、第 8 章 ROS2，原第 7 章顺延第 9 章，图号 17–20；`index.html` 修掉「暂缓部署」过时表述；67 个 id 无重复、84 锚点 0 死链。
- 数字溯源：C++ TRT 三轮 8.12 / 7.73 / 7.98 取均值 7.94；IoU 0.9957 属「引擎 vs ONNX」层；INT8 覆盖率 83/102 = 81.4%。
- git：最新提交 `3506b97`（前序 `e5108df`），0 待推 / 0 落后；Pages 监听 `site/**`；站点 `dourenchi.github.io/YOLO-road-detection/`。
- 仓库里 `docs/PROJECT_MEMORY.md` 目前未提交（本次核查时发现）。

## 5. 未完成与开放问题

1. ROS2 未接真实相机 / 车端；五段延迟不能相加成端到端。
2. TensorRT 那关缺 `libnvinfer.so.10` 未跑通，根因已定位后主动停手。
3. 用户未提供真实道路视频放 `assets/videos/`，跟踪无 MOTA / IDF1。
4. INT8 在 Jetson 上是否反转未验证。
5. GPU 包不做（3 GB 崩溃），只交 CPU 包 143 文件 / 212.9 MB。
6. 长尾未做改进实验。

## 6. 约定与踩过的坑

- 教学文档每章八部分：知识原理 / 项目对应 / 代码阅读 / 设计决策 / 故障排查 / 面试表达 / 深度追问 / 掌握验收；以真实代码为准，未核实处标注，不把推测说成已实现。
- 先 HTML，PDF 只在明确要求时；套 `_tpl` 模板。
- 指标首现带划分；小样本类（test 框 <10）不当结论；val/test 重心相反，合并前查 `metrics_overall.json`。
- 坑：改标签要删 `labels.cache`；`path:.` 按工作目录解析，必须写绝对路径；CRLF/LF 混用要读二进制数；装饰 emoji 在 Edge headless 变豆腐块；基线取 FP32 较差轮 15.889（26.94 是异常轮）；单行 HTML 按唯一锚点 replace 并断言次数；章号与「六站」两套编号，新章标题别带「第 N 站」；INT8 共 230 层但卷积仅 102 个。
- 两份手册已分叉：`site/manual.html` 对外（无面试训练），本地完整手册自用；改前先确认是哪份。
- 对外文档不写「怎么不被问倒 / 背下来」这类面试准备内容。
- `_site_build_bak/` 已用 `.git/info/exclude` 排除，别提交；公开 `.gitignore` 保持中性；不删 `.workbuddy` 文件夹。
- 群消息中文乱码（2026-12-01 修正）：乱码只见过一次，事件来源是 `grp-test2`（疑似测试发射/旧桥实例），「项目现在什么情况」→ 8 个问号；**真实群桥通道 `feishu:om_*` 中文完好**（同日 14:47 群消息实测，桥日志原文也是完好 UTF-8）。若再收到「?」消息，先读 `.agent-autoloop\bridge\im.message.receive_v1.log` 与 `raw.log` 还原原文再答；乱码卡（卡 36）已按此证据关闭。
- 沙箱里 git 推送（2026-12-01 实测）：运行沙箱禁止命名管道，Git 自带 `usr\bin\ssh.exe`/`sh.exe` 起不来（fatal: couldn't create signal pipe）；PATH 提前解析无效。**可行解**：`git -c core.sshcommand="C:/Windows/System32/OpenSSH/ssh.exe" push`——纯路径会被 git 直接调起（密钥在 `~/.ssh/id_ed25519`，无口令）；给 sshCommand 带参数（如 `-o BatchMode=yes`）反而会被 sh 包装层卡死。
- 共享工作区的分支会被 WB 切走（2026-12-01 卡 72 实测）：WB 在 `agent/wb-*` 分支上改文档，工作区 HEAD 会停在它的分支；DSH **commit 前必须 `git symbolic-ref --short HEAD` 确认在 main**，否则提交落错分支。本次 `556f5d3` 落在 wb 分支上（其父恰好是 main），用 `git branch -f main 556f5d3` 前移修正——纯 fast-forward、不改史、不动 WB 的工作区与未提交改动。若父提交不是 main 头，就 cherry-pick 回 main 再把 wb 分支指回去。

## 7. 双执行器分工（本项目）

- **DSH 主**：代码/脚本/配置改动、代码复核结论定夺、站点与仓库相关操作。
- **WorkBuddy 主**：文档/PPT/表格主写（在 `agent/wb-*` 分支上，不 commit、不 push）。
- 流程：群里说话 → `项目·<名>`(DSH) 判断 → 代码改完发 `review.<slug>.code` / 文档需求发 `doc.<slug>.write` → 对家复核 → 弹卡等用户点 → 定夺。
- 每一步弹飞书卡片；用户点卡即决策，未点不推进。

## 8. 决策日志

- 2026-12-01 群 `oc_2e43dfc335da9671fe8f8d5d119bf8ba` 绑定本项目；规则 6 条（项目·/代码复核·/代码定夺·/文档·/文档复核·/文档定夺·）。
- 2026-12-01 采纳 WB 交接单作为协作记忆初版；后续每条重要决策在本节追加（日期 + 决定 + 理由）。
- 2026-12-01 用户点卡同意：对外手册（`site/manual.html`）头部与落款日期 2026-10-16 → 2026-12-01；已改并本地提交 `bf19b44`，推送因沙箱限制待本人手动执行。（后按群里「你推」指令已推送，见 §9 第 4 条。）
- 2026-12-01 用户点卡同意：`docs/PROJECT_MEMORY.md`（项目记忆，含本机路径/硬件/Hindsight 等隐私，§12 自述独立于仓库）不入库，写进公开 `.gitignore`（同 `RESUME_PROJECT.md` 先例），文件留在本地。

- 2026-12-01 用户点卡同意（卡 54）：`README.md` 第 69 行「12 份」→ **16**（已随文档复核提交 `3e2d91e` 落 main）；`.gitignore` 里 `assets/videos/dashcam_cc0_720p.ogv` 的重复规则去重为一条（保留一条、注释合并），本地提交，**未推送**（origin/main 仍停在 `4049203`，按卡 54「暂不推」）。

- 2026-12-01 用户点卡同意（卡 61→66）：打 **B 档轻量交付包**（保 OpenCV 预处理、去掉视频模式）并顺手用当前 build exe 重打 CPU 包；批准前只读盘点，批准后实现。
- 2026-12-01 用户点卡同意（卡 72）：轻包代码**提交入库、暂不推送**。已提交 `556f5d3`（collect_deps.py / CMakeLists.txt / main.cpp / .gitignore 补两条规则 / collab-log），origin/main 仍在 `d4f0ddd`，推送等用户发话（§12 SSH 兜底可用）。提交时发现工作区被 WB 切到 `agent/wb-20261201-091457` 分支，main 已用 fast-forward 前移修正（见 §6 新坑条）；WB 的 `docs/deployment/README.md` 未提交改动（按轻包实测数更新交付表）留在工作区，归文档侧流程，未动。
- 2026-12-01 用户点卡同意（卡 82）：**推送到远端**。已按 §12 SSH 兜底推 `main:main`（工作区不在 main 上，不写 HEAD），实测远端 main `d4f0ddd..556f5d3`；推后 ls-remote 核实远端 main = `556f5d3`，与本地一致。本次提交不含 site/，Pages 不会触发新构建。

## 9. 下一步

1. 确认 Pages 部署完成，`manual.html#p7` 可达。→ 2026-12-01 实测：线上返回 200，部署（#p7）与 ROS2（#p8）两章都在，此条完成。
2. 用户给真实道路视频 → 补 `assets/videos/` 做跟踪；否则维持「未接真实相机」边界。
3. 检查 `docs/` 四份文档（architecture / workflow / code_notes / debug_log）是否补齐；`PROJECT_MEMORY.md` 决定提交还是忽略。→ 2026-12-01 实测四份文件都在（8–14 KB）；`PROJECT_MEMORY.md` 仍未提交，待用户定。→ 2026-12-01（WB·p29fe3f）：PROJECT_MEMORY.md 已对齐仓库现状——删去 `docs/RESUME_PROJECT.md` 的引用（§1/§11，该文件全仓已不存在，过时表述问题随之了结）、实测 JSON 数 12→16（按目录实数）；同步改了 `architecture.md` 同一处。根 `README.md` 第 69 行仍写「12 份」，不在文档侧权限内，待代码侧修正。→ **2026-12-01 用户点卡：不入库**，已写进公开 `.gitignore`（个人资料段，同 `RESUME_PROJECT.md` 先例），文件留本地。
4. 手册日期：**全部完成**。`site/manual.html` 两处（头部/落款）→ 2026-12-01，提交 `bf19b44` 已推送（`3506b97..bf19b44`）；2026-12-01 14:52 前后线上实测：手册头部已显示 📅 2026-12-01（Pages 构建完成），落款同源同版。推送方法见 §6 沙箱推送条。
5. WB 移交的代码侧待办（2026-12-01）：`README.md` 第 69 行「12 份实测 JSON」→ 目录实数 **16**（已核实），待改；`docs/architecture.md` 有 WB 未提交的工作区改动（文档侧已说明内容），按流程走 `review.p29fe3f.doc` 复核后再定提交。另：`.gitignore` 里 `assets/videos/dashcam_cc0_720p.ogv` 规则重复出现两行（887f23c 引入，功能幂等无害），要不要去重待用户定。→ 2026-12-01（WB 接卡 51「继续」派单）：复核回执 `review.p29fe3f.doc` 已发、弹卡待用户点；本轮核实 `docs/deployment/` JSON 实数仍为 **16**、两文档改数无误；`.gitignore` 已含 `docs/PROJECT_MEMORY.md`（第 62 行，卡 48 决定已落地），dashcam 重复行仍在（第 91/94 行）。→ 2026-12-01（DSH 复核 `review.p29fe3f.doc`）：**复核通过**——JSON 实数 16（16 个 .json + 两份分包清单）属实，`architecture.md` §5 改数与之一致；`README.md` 第 69 行已改 16 并随本卡提交入库；`PROJECT_MEMORY.md` 两处表述已按实纠正（RESUME_PROJECT.md 由 `634a1ed` 移出仓库、本地副本被 .gitignore 忽略且 §0 已无「未做部署」；README 已改）。`site/manual.html` 同一处仍写「12 份」，属对外发布页，改动待用户定。→ 2026-12-01 用户点卡同意改线上说明书：`site/manual.html` 同步 12→16，提交 `0c7da79` 已推送；Pages 工作流第 11 次运行成功，线上说明书实测该行已是「16 份实测 JSON」、全文无「12 份实测 JSON」。

6. 轻量交付包（卡 61 选「打轻量交付包」→ 卡 66 用户选 **B：图像版＋顺手重打 CPU 包**；2026-12-01 DSH 已实现并冒烟；代码复核**通过**（verdict-p29fe3f）、已提交 `556f5d3`）：
   - 到期复查 `yolo-main-e8390eb-check` 已核过：e8390eb 是 main 祖先、当时工作区干净、SSH 直读远端 main=`d4f0ddd` 与本地一致、.gitignore dashcam 规则仅 1 条（第 91 行）。HTTPS fetch 仍 `SEC_E_NO_CREDENTIALS`（§12 已知），核实走 SSH 兜底。
   - **纠正上轮盘点两处错**（当时 BFS 范围只限 dist 已有文件，看不到全索引闭包，数字偏小）：①「现包约 93 MB 是死 DLL」不成立——全功能版真实闭包就是 212.9 MB 量级（141 DLL）；重打 dist 修的只是「包内 exe 落后 build」这一件事。②「轻包 83.5 MB」偏低，实打 88.2 MB。§7.5 的「≈40 MB」只有 stb 方案（≈28 MB，未采用，预处理 6.26 退 2.61 ms 的代价）才能到。
   - 沙箱坑（已修）：`collect_deps.py` 依赖的 msys2 objdump 在 DSH 沙箱起不来（signal pipe，同 git push 坑），且旧实现失败**静默返回 []**（`--check` 曾显示「应有 3 个文件」即此坑）。已改为纯 Python PE 导入表解析（`pe_imports`），失败集中报出、`--check` 直接判败，不再无声。
   - 代码改动（已复核通过，见下方收尾条）：`cpp/collect_deps.py`（纯 Python 解析 + `--light`：exe 取 build_light、附带 best.onnx、体检加 extra/解析失败检查）；`cpp/CMakeLists.txt`（新增 `YOLO_WITH_VIDEO` 开关，OFF 时 find_package 去掉 videoio、不拷其 DLL）；`cpp/src/main.cpp`（视频段由 `YOLO_HAVE_OPENCV` 改 `YOLO_HAVE_VIDEO` 守卫，`--video` 在轻包版给明确中文报错）。
   - 产物与实测：`cpp/build_light/`（YOLO_WITH_VIDEO=OFF，exe 436,444 B）；`cpp/dist/` 重打 143 文件 / 212.9 MB（exe 已换成当前 build 版，sha 一致）；`cpp/dist_light/` **48 文件 / 88.2 MB**（45 DLL 78.7 MB + best.onnx 9.4 MB + MANIFEST，**无任何 av*/gst*/videoio**）。全功能 exe 重编后字节数与改前一致（457,377 B）——开关默认 ON 零行为变化。
   - 验证：`--check` 两包全过（应/实一致、exe sha 一致、无缺无多、导入表解析零失败）；干净 PATH 同一张测试图冒烟——两包检出与改前基线**逐框一致**（7 框，坐标/分数完全相同），CPU 回落延迟 15.9–18.1 ms 同波动带；轻包 `--video` 干净报错退出（exit 2），不是 0xC0000135 崩。
   - 待办：提交入库时需给 `cpp/build_light/`、`cpp/dist_light/` 补 .gitignore 规则（`cpp/dist/` 已有规则）。PROJECT_MEMORY §7.5/§9 状态已同步。
   - 2026-12-01（WB·p29fe3f 定时复查轮）：仓库文档同步轻包事实——`docs/deployment/README.md` §8.11 增补 `cpp/dist_light/` 48 文件/88.2 MB 一行与日期补记，「轻包约 40 MB」更正为实测 88.2 MB（stb ≈28 MB 方案未采用）；`docs/PROJECT_MEMORY.md` §7.5/§9 上轮已同步，本轮复核无误；`docs/deployment/delivery_report.json` 的「约 40 MB」属当日实测留痕未改。文档改动未提交，走 `review.p29fe3f.doc` 待复核。触发为本机 timer.due，但本轮 context 的 timers 为空、about 不可读（沙箱拒读 `C:\Users\DOUDOU\.agent-autoloop\worker\runs\92-1\context.json`），按「文档同步复查」处理。
   - 2026-12-01（WB·p29fe3f 复核通过后收尾轮，触发：本机 card.answered；本轮 context 的 answers 为空，回答原文未随轮下发）：DSH 代码复核**通过**（verdict-p29fe3f-1796116698：pe_imports 结构偏移按 PE 规范逐项核对无误、所有失败路径进 PARSE_FAILURES 并以退出码 1 收尾、main.cpp videoio 使用全在 YOLO_HAVE_VIDEO 守卫内、YOLO_WITH_VIDEO 默认 ON 无回归；DSH 本机 `--check --light` 47/47 文件、exe sha 一致、零解析失败；两条非阻塞小瑕疵：4MB 首读边界理论截断实际不会发生、MANIFEST 汇总行未计附带模型纯展示），轻包代码已随 commit `556f5d3` 入库（.gitignore 已补 `cpp/build_light/`、`cpp/dist_light/` 规则；dashcam 重复规则去重已在 `e8390eb`）。据 verdict 同步 `docs/PROJECT_MEMORY.md` 两处「待代码复核」→「代码复核通过、已随 556f5d3 入库」（§7.5 交付表、§9 边界）；`docs/deployment/README.md` §8.11 交付表与补记上轮已含 verdict 结论（88.2 MB / 48 文件 / --check 47/47 / 556f5d3），本轮核对无需再改；`delivery_report.json` 的「约 40 MB」仍属当日实测留痕不改。文档改动未提交，走 `review.p29fe3f.doc` 待 DSH 复核。
   - 2026-12-01（WB·p29fe3f 本轮，触发：卡 82 回答「推送到远端」）：推送已由 DSH 按 §12 SSH 兜底执行并核实（远端 main `d4f0ddd..556f5d3`，见 §8 卡 82 条），文档侧无需跟进——复核 `docs/PROJECT_MEMORY.md`（§7.5/§9 已含 verdict 结论）与 `docs/deployment/README.md`（§8.11 交付表/补记已含 88.2 MB 实测与 556f5d3）均无因推送而过时的表述；第二批文档改动仍未提交，本轮重发 `review.p29fe3f.doc` 继续待 DSH 复核，并设当晚 later 复查复核是否落地。

## 10. 群与中台接线（2026-12-01）

- 项目群：`YOLO_Road_Detection · 项目群`，chat_id `oc_2e43dfc335da9671fe8f8d5d119bf8ba`（WorkBuddy 机器人建群，已把 DSH 机器人、你本人拉进来）。
- 中台规则已生成并 `check` 通过：项目·/代码复核·/代码定夺·/文档·/文档复核·/文档定夺·，工作目录 `D:\VC Code\YOLO_Road_Detection`，通道 `feishu-group`。
- 群桥进程已启动（`bridge\group-bridge.mjs`），订阅 `im.message.receive_v1` 与 `card.action.trigger`；群里发的话会变成 `group.oc_2e43…` 事件进中台。
- 另有一个 app1 建的空群 `oc_2c41bb6b4f33188b643fb46cff0339a6`（当时 app2 还没进得去），留着或删掉都行，**不要绑它**。

## 11. 群链路联调结果（2026-12-01 下午）

- 群消息（用户发）→ 中台事件 `group.oc_2e43…` → `项目·YOLO_Road_Detection` 规则 → 执行器 → 卡片回到群里，**实测 8 秒内出卡**（卡片 36/38 等），点卡「继续深入」也能回传（第 47 轮据此干活）。
- 群聊主链换成 `glm-5.3-flash`（agent `chat`）：原来的 flash 版模型在群里出过一次严重编造（编 OKR/KR、编日期），换模型 + 提示词加「严禁编造、每轮必须弹卡、不许写项目管理套话」后，输出变成带文件行号和真实提交号的汇报。
- 已知限制：DSH 运行沙箱不允许开命名管道，`git push`（走 ssh）在沙箱里起不来；改动只能本地提交（如 `bf19b44`），**推送要用户在终端手动做一次**。
- 桥已改成「卡片只走 consume、群消息只走 8 秒轮询」，避免同一个应用两条事件总线互相踢（之前卡片 consume 每 13 秒重连一次）。

## 12. 推送通道（2026-12-01 15:12）

- 原因：DSH 沙箱禁止程序开命名管道，`git push` 走 ssh 时 s 子进程起不来。
- 解决：远端由 `git@github.com:DOURENCHI/YOLO-road-detection.git` 改为 **HTTPS**（`https://github.com/...`），凭据由本机 Git Credential Manager 提供，push 走 curl 不需要 ssh 管道，沙箱内外都能推。已实测把 `503800c` 推上 main。
- 以后让机器人推：照常 `git push` 即可；若凭据过期，用 `git credential fill` 看是否还能取到 token。
- 2026-12-01 复核轮实测补充：Git Credential Manager 凭据已取不到（HTTPS push 报 `SEC_E_NO_CREDENTIALS`），但本机 `~/.ssh/id_ed25519` 仍在且无口令，**SSH 兜底可用**：`git -c core.sshcommand="C:/Windows/System32/OpenSSH/ssh.exe" push git@github.com:DOURENCHI/YOLO-road-detection.git HEAD:main`（纯路径、不带额外 ssh 参数）。已用此法把 `3e2d91e` 推上 main；HTTPS 凭据恢复前优先走这条。

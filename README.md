# 齐了么 / BeatLock

把歌曲锁到**恒定 BPM + 刚性网格**，方便 Pioneer DJ Rekordbox（Normal 分析）导入后网格稳定、拍点贴线。

## Jump 黄金模板 · v10（HP 考核窗）

| 项 | 值 |
|----|-----|
| 第一鼓 / 网格起点 | **6.3873s** |
| 考核终点 | **182.0s = 3:02**（此后 breakdown 不硬考） |
| BPM | **129.66 → 锁 129.65** |
| 窗内测算拍入格 | **100%**（门禁 ≥90%） |
| 忽快忽慢 P95 | **7.10%**（门禁 ≤10%，目标 ≤5%） |
| 工作稿 | `Jump_beatlock_v10_129.65bpm.mp3` |
| 建议过检名 | `bot_Jump_beatlock_v10_129.65bpm.mp3`（仅检查「可以」后改名） |

**口径 `eval_window_v1`**：入格 hits = 测算拍子（`beat_track` on percussive，≤40ms 吸到 kick）；窗口 `[第一鼓, 3:02]`；intro/breakdown 不硬考。

锁前才放行：源曲入格 ≥90%（`pre_window_onbeat`）且残差斜率未显示 BPM 错误，才拉伸。`bot_` 改名还要成品泵 P95 ≤10%，并读同目录 `.check.json` 里的 `pre_window_onbeat` / `pre_lock_slope`。拉伸后再测入格不算通过。拼接若留下听感 click（`click_gate_pass`），同样不送检。第一鼓取持续踢鼓段的起点，intro 假峰不打开考核窗。

出稿走本机热路径：进程内 librubberband，立体声一次拉完。Jump 回归是短合成，不在每首测歌时整曲重导。性能改动不放宽 click、入格或锁前门槛。

复现（检查=自检同一脚本）：

```bash
backend/.venv/bin/python scripts/check_ingrid.py \
  --audio output/check_inbox/Jump_beatlock_v10_129.65bpm.mp3
```

## 本地运行

```bash
# backend
cd backend && python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 4177

# frontend
cd frontend && npm i && npm run dev -- --host 0.0.0.0 --port 4173
```

## 原则

- 打击-only 锚点（kick / hihat / rim）；禁用 pad、lead、吉他、bass、sub-bass、旋律
- 一个全局 BPM + 刚性网格；breakdown 不跟假拍
- 禁止 kick_vN / 刷分改口径

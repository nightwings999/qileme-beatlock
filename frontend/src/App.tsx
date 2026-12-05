import { useMemo, useRef, useState, type DragEvent, type FormEvent } from 'react'

type StabilizeResponse = {
  job_id: string
  filename: string
  download_url: string
  source_bpm: number
  target_bpm: number
  drift_pct: number
  stretch_applied: boolean
  ready_for_check?: boolean
  pre_lock_onbeat?: number | null
  pre_window_onbeat?: number | null
  pre_lock_slope?: number | null
  splice_ticks?: number | null
  message: string
  beat_count: number
  mean_stretch_ratio: number
  max_stretch_ratio: number
  original_name: string
  lock_mode?: string
  anchor_sec?: number
  grid_anchor_sec?: number
  first_drum_sec?: number
  first_kick_sec?: number
  rekordbox_bpm?: number
}

const ACCEPT = '.wav,.mp3,.flac,.aiff,.aif,.m4a,.ogg'

export default function App() {
  const inputRef = useRef<HTMLInputElement>(null)
  const [file, setFile] = useState<File | null>(null)
  const [dragging, setDragging] = useState(false)
  const [targetBpm, setTargetBpm] = useState('130.65')
  const [lockMode, setLockMode] = useState<'beatlock' | 'kick' | 'hard' | 'gentle'>('beatlock')
  const [anchorHint, setAnchorHint] = useState('14.76')
  const [maxRatioDev, setMaxRatioDev] = useState(3)
  const [skipDrift, setSkipDrift] = useState(1.5)
  const [busy, setBusy] = useState(false)
  const [downloading, setDownloading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [result, setResult] = useState<StabilizeResponse | null>(null)
  const [inboxPct, setInboxPct] = useState(0)
  const [inboxNote, setInboxNote] = useState<string | null>(null)
  const [inboxBusy, setInboxBusy] = useState(false)

  const fileLabel = useMemo(() => {
    if (!file) return '拖入曲目，或点击选择'
    const mb = (file.size / (1024 * 1024)).toFixed(1)
    return `${file.name} · ${mb} MB`
  }, [file])

  function takeFile(next: File | null | undefined) {
    if (!next) return
    setFile(next)
    setResult(null)
    setError(null)
  }

  function sendToInbox(next: File) {
    takeFile(next)
    setInboxBusy(true)
    setInboxPct(0)
    setInboxNote('等待服务器收下…')
    const uploadId = Math.random().toString(36).slice(2, 10)
    const statusUrl = `/api/inbox/status?name=${encodeURIComponent(next.name)}&upload_id=${uploadId}`
    let stopped = false
    const timer = window.setInterval(async () => {
      if (stopped) return
      try {
        const res = await fetch(statusUrl, { cache: 'no-store' })
        if (!res.ok) return
        const data = (await res.json()) as { bytes?: number }
        const got = data.bytes ?? 0
        const pct = Math.min(99, Math.floor((got * 100) / next.size))
        setInboxPct(pct)
        const gotMb = (got / (1024 * 1024)).toFixed(2)
        const allMb = (next.size / (1024 * 1024)).toFixed(2)
        setInboxNote(`服务器已收到 ${gotMb} / ${allMb} MB`)
      } catch {
        /* the POST result is what decides success */
      }
    }, 400)
    const finish = () => {
      stopped = true
      window.clearInterval(timer)
      setInboxBusy(false)
    }
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `/api/inbox?name=${encodeURIComponent(next.name)}&upload_id=${uploadId}`)
    xhr.setRequestHeader('Content-Type', 'application/octet-stream')
    xhr.onload = () => {
      finish()
      let data: { name?: string; bytes?: number; detail?: string } = {}
      try {
        data = JSON.parse(xhr.responseText) as typeof data
      } catch {
        data = {}
      }
      if (xhr.status !== 200 || data.bytes !== next.size) {
        setInboxPct(0)
        const got = data.bytes ?? 0
        setInboxNote(
          xhr.status === 200
            ? `没收全：服务器 ${got} 字节，文件 ${next.size} 字节`
            : data.detail || `上传失败 (${xhr.status})，服务器没收全`,
        )
        return
      }
      setInboxPct(100)
      const mb = (data.bytes / (1024 * 1024)).toFixed(2)
      setInboxNote(`已收下 ${data.name ?? next.name} · ${mb} MB`)
    }
    xhr.onerror = () => {
      finish()
      setInboxPct(0)
      setInboxNote('连接中断，服务器没收全')
    }
    xhr.send(next)
  }

  function onDrop(e: DragEvent) {
    e.preventDefault()
    setDragging(false)
    const dropped = e.dataTransfer.files?.[0]
    if (dropped) sendToInbox(dropped)
  }

  async function onSubmit(e: FormEvent) {
    e.preventDefault()
    if (!file) {
      setError('请先选择音频文件')
      return
    }
    setBusy(true)
    setError(null)
    setResult(null)

    const body = new FormData()
    body.append('file', file)
    if (targetBpm.trim()) body.append('target_bpm', targetBpm.trim())
    body.append('lock_mode', lockMode)
    if (anchorHint.trim()) body.append('anchor_sec', anchorHint.trim())
    body.append(
      'max_ratio_dev',
      String(lockMode === 'gentle' ? maxRatioDev / 100 : 0.1),
    )
    body.append('skip_drift_pct', String(skipDrift))
    body.append('force', String(lockMode !== 'gentle'))
    // beatlock / kick share the first-kick hint

    try {
      const res = await fetch('/api/stabilize', { method: 'POST', body })
      const data = await res.json().catch(() => ({}))
      if (!res.ok) {
        throw new Error(
          typeof data.detail === 'string'
            ? data.detail
            : data.message || `处理失败 (${res.status})`,
        )
      }
      setResult(data as StabilizeResponse)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setBusy(false)
    }
  }

  async function onDownload() {
    if (!result?.download_url) return
    setDownloading(true)
    setError(null)
    try {
      // Blob + object URL: reliable through Vite proxy / Cursor Ports,
      // where <a download> is often ignored for audio.
      const res = await fetch(result.download_url)
      if (!res.ok) {
        throw new Error(`下载失败 (${res.status})`)
      }
      const blob = await res.blob()
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = result.filename || 'qileme-export.mp3'
      document.body.appendChild(a)
      a.click()
      a.remove()
      URL.revokeObjectURL(url)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setDownloading(false)
    }
  }

  return (
    <div className="relative mx-auto flex min-h-screen max-w-3xl flex-col px-5 py-10 sm:py-14">
      <header className="rise mb-10">
        <p className="brand mb-3 text-sm font-semibold tracking-[0.22em] text-[var(--mint)] uppercase">
          齐了么
        </p>
        <h1 className="max-w-xl text-4xl leading-[1.05] font-extrabold tracking-tight text-[var(--sand)] sm:text-5xl">
          拍子齐了吗？一键锁成恒定网格
        </h1>
        <p className="mt-4 max-w-lg text-base leading-relaxed text-[color-mix(in_oklab,var(--sand)_72%,transparent)]">
          本地处理老歌 / 实录，导出后进 Rekordbox 用 Normal 分析，网格尽量像电子乐一样齐。
        </p>
      </header>

      <form onSubmit={onSubmit} className="rise space-y-6" style={{ animationDelay: '80ms' }}>
        <div
          role="button"
          tabIndex={0}
          onKeyDown={(ev) => {
            if (ev.key === 'Enter' || ev.key === ' ') inputRef.current?.click()
          }}
          onDragEnter={(e) => {
            e.preventDefault()
            setDragging(true)
          }}
          onDragOver={(e) => e.preventDefault()}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          onClick={() => inputRef.current?.click()}
          className={`rounded-2xl border border-dashed bg-[color-mix(in_oklab,var(--panel)_88%,black)] px-6 py-14 text-center transition ${
            dragging ? 'drop-active border-[var(--mint)]' : 'border-[var(--line)]'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept={ACCEPT}
            className="hidden"
            onChange={(e) => {
              const picked = e.target.files?.[0]
              if (picked) sendToInbox(picked)
            }}
          />
          <p className="text-lg font-medium text-[var(--sand)]">{fileLabel}</p>
          <p className="mt-2 text-sm text-[color-mix(in_oklab,var(--sand)_55%,transparent)]">
            wav / mp3 / flac / aiff / m4a · 不限 10MB · 整首直接传
          </p>
        </div>

        <div id="upload" className="rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-lg font-bold text-[var(--sand)]">上传整首</h2>
            <span className="text-xs text-[color-mix(in_oklab,var(--sand)_55%,transparent)]">
              不切分，不限 10MB
            </span>
          </div>
          <p className="mt-2 text-sm leading-relaxed text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
            大文件走这里，不用聊天附件。进度是服务器已经写进磁盘的大小，收齐字节后才显示已收下。
          </p>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button
              type="button"
              disabled={inboxBusy}
              onClick={() => inputRef.current?.click()}
              className="rounded-xl bg-[var(--mint)] px-4 py-2.5 text-sm font-semibold text-[#08110e] disabled:opacity-40"
            >
              {inboxBusy ? '正在上传…' : '选择整首并上传'}
            </button>
            <span className="text-sm text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
              {inboxNote ?? (file ? file.name : '还没有文件')}
            </span>
          </div>
          <div className="mt-3 h-2 overflow-hidden rounded-full bg-[var(--panel-2)]">
            <div
              className="h-full bg-[var(--mint)] transition-[width]"
              style={{ width: `${inboxPct}%` }}
            />
          </div>
        </div>

        <div className="grid gap-4 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-5 sm:grid-cols-2">
          <fieldset className="sm:col-span-2">
            <legend className="mb-2 text-sm text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
              锁定方式
            </legend>
            <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
              <label
                className={`cursor-pointer rounded-xl border px-3 py-3 text-sm ${
                  lockMode === 'beatlock'
                    ? 'border-[var(--mint-dim)] bg-[color-mix(in_oklab,var(--mint)_10%,transparent)]'
                    : 'border-[var(--line)] bg-[var(--panel-2)]'
                }`}
              >
                <input
                  type="radio"
                  className="mr-2 accent-[var(--mint)]"
                  checked={lockMode === 'beatlock'}
                  onChange={() => setLockMode('beatlock')}
                />
                <span className="font-semibold">BeatLock（推荐）</span>
                <span className="mt-1 block text-[color-mix(in_oklab,var(--sand)_55%,transparent)]">
                  先测准 BPM/第一拍，再锁网格；breakdown 不跟假拍
                </span>
              </label>
              <label
                className={`cursor-pointer rounded-xl border px-3 py-3 text-sm ${
                  lockMode === 'kick'
                    ? 'border-[var(--mint-dim)] bg-[color-mix(in_oklab,var(--mint)_10%,transparent)]'
                    : 'border-[var(--line)] bg-[var(--panel-2)]'
                }`}
              >
                <input
                  type="radio"
                  className="mr-2 accent-[var(--mint)]"
                  checked={lockMode === 'kick'}
                  onChange={() => setLockMode('kick')}
                />
                <span className="font-semibold">强底鼓网格</span>
                <span className="mt-1 block text-[color-mix(in_oklab,var(--sand)_55%,transparent)]">
                  旧 kick 模式；拍号曾按目标 BPM 编号
                </span>
              </label>
              <label
                className={`cursor-pointer rounded-xl border px-3 py-3 text-sm ${
                  lockMode === 'hard'
                    ? 'border-[var(--mint-dim)] bg-[color-mix(in_oklab,var(--mint)_10%,transparent)]'
                    : 'border-[var(--line)] bg-[var(--panel-2)]'
                }`}
              >
                <input
                  type="radio"
                  className="mr-2 accent-[var(--mint)]"
                  checked={lockMode === 'hard'}
                  onChange={() => setLockMode('hard')}
                />
                <span className="font-semibold">折中硬锁（v3）</span>
                <span className="mt-1 block text-[color-mix(in_oklab,var(--sand)_55%,transparent)]">
                  全曲拍点 + ±10%；稳段更好，breakdown 可能偏
                </span>
              </label>
              <label
                className={`cursor-pointer rounded-xl border px-3 py-3 text-sm ${
                  lockMode === 'gentle'
                    ? 'border-[var(--mint-dim)] bg-[color-mix(in_oklab,var(--mint)_10%,transparent)]'
                    : 'border-[var(--line)] bg-[var(--panel-2)]'
                }`}
              >
                <input
                  type="radio"
                  className="mr-2 accent-[var(--mint)]"
                  checked={lockMode === 'gentle'}
                  onChange={() => setLockMode('gentle')}
                />
                <span className="font-semibold">柔和防抽搐</span>
                <span className="mt-1 block text-[color-mix(in_oklab,var(--sand)_55%,transparent)]">
                  限幅拉伸，听感更稳，网格可能略有偏差
                </span>
              </label>
            </div>
          </fieldset>

          <label className="block text-sm">
            <span className="mb-1.5 block text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
              目标 BPM（写入文件名，Rekordbox 对照用）
            </span>
            <input
              value={targetBpm}
              onChange={(e) => setTargetBpm(e.target.value)}
              inputMode="decimal"
              placeholder="例如 130.65"
              className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2.5 outline-none focus:border-[var(--mint-dim)]"
            />
          </label>

          {lockMode === 'beatlock' || lockMode === 'kick' ? (
            <label className="block text-sm sm:col-span-1">
              <span className="mb-1.5 block text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
                第 1 拍大概位置（秒，可粗略）
              </span>
              <input
                value={anchorHint}
                onChange={(e) => setAnchorHint(e.target.value)}
                inputMode="decimal"
                placeholder="14.6"
                className="w-full rounded-xl border border-[var(--line)] bg-[var(--panel-2)] px-3 py-2.5 outline-none focus:border-[var(--mint-dim)]"
              />
              <span className="mt-1 block text-xs text-[color-mix(in_oklab,var(--sand)_50%,transparent)]">
                Jump：正向约 14.6–14.7；逆向「还有 3:44.8」→ 约 14.76。软件在附近精测底鼓峰
              </span>
            </label>
          ) : (
            <>
              <label className="block text-sm">
                <span className="mb-1.5 block text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
                  跳过阈值 · {skipDrift.toFixed(1)}%
                </span>
                <input
                  type="range"
                  min={0}
                  max={5}
                  step={0.1}
                  value={skipDrift}
                  onChange={(e) => setSkipDrift(Number(e.target.value))}
                  className="w-full accent-[var(--mint)]"
                />
              </label>
              <label className="block text-sm sm:col-span-2">
                <span className="mb-1.5 block text-[color-mix(in_oklab,var(--sand)_70%,transparent)]">
                  单段拉伸限幅 ±{maxRatioDev.toFixed(1)}%
                </span>
                <input
                  type="range"
                  min={1}
                  max={8}
                  step={0.5}
                  value={maxRatioDev}
                  onChange={(e) => setMaxRatioDev(Number(e.target.value))}
                  className="w-full accent-[var(--mint)]"
                />
              </label>
            </>
          )}
        </div>

        <button
          type="submit"
          disabled={busy || !file}
          className="w-full rounded-2xl bg-[var(--mint)] px-5 py-3.5 text-base font-semibold text-[#08110e] transition enabled:hover:brightness-105 disabled:cursor-not-allowed disabled:opacity-40"
        >
          {busy ? '正在对齐拍子…' : '齐了么 · 开始处理'}
        </button>
      </form>

      {error && (
        <div
          className="rise mt-6 rounded-2xl border border-[color-mix(in_oklab,var(--danger)_45%,transparent)] bg-[color-mix(in_oklab,var(--danger)_12%,black)] px-4 py-3 text-sm text-[#ffd2cb]"
          role="alert"
        >
          {error}
        </div>
      )}

      {result && (
        <section
          className="rise mt-6 space-y-4 rounded-2xl border border-[var(--line)] bg-[var(--panel)] p-5"
          style={{ animationDelay: '60ms' }}
        >
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-xl font-bold text-[var(--sand)]">处理结果</h2>
            <span
              className={`rounded-full px-3 py-1 text-xs font-semibold tracking-wide ${
                result.ready_for_check
                  ? 'bg-[color-mix(in_oklab,var(--ok)_18%,transparent)] text-[var(--ok)]'
                  : 'bg-[color-mix(in_oklab,var(--danger)_18%,transparent)] text-[#ffd2cb]'
              }`}
            >
              {result.ready_for_check
                ? '可送检'
                : result.stretch_applied
                  ? '已拉伸，未送检'
                  : '拒绝拉伸'}
            </span>
          </div>

          <p className="text-sm leading-relaxed text-[color-mix(in_oklab,var(--sand)_78%,transparent)]">
            {result.message}
          </p>

          <p className="rounded-xl border border-[var(--mint-dim)] bg-[color-mix(in_oklab,var(--mint)_10%,transparent)] px-3 py-2.5 text-sm font-semibold text-[var(--mint)]">
            {result.ready_for_check
              ? `Rekordbox 请输入 BPM ${(result.rekordbox_bpm ?? result.target_bpm).toFixed(2)}（文件名已标注）`
              : `未放行。选定 BPM ${(result.rekordbox_bpm ?? result.target_bpm).toFixed(2)}，锁前入格未过，不要按成品自检改 bot_ 名。`}
          </p>

          <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
            <Stat label="源 BPM" value={result.source_bpm.toFixed(2)} />
            <Stat label="目标 BPM" value={result.target_bpm.toFixed(2)} />
            <Stat
              label="锁前入格"
              value={
                (result.pre_window_onbeat ?? result.pre_lock_onbeat) == null
                  ? '—'
                  : `${(result.pre_window_onbeat ?? result.pre_lock_onbeat).toFixed(1)}%`
              }
            />
            <Stat
              label="锁前斜率"
              value={
                result.pre_lock_slope == null
                  ? '—'
                  : `${result.pre_lock_slope.toFixed(1)}`
              }
            />
            <Stat
              label="成片第一鼓"
              value={
                (result.first_drum_sec ?? result.first_kick_sec ?? 0) > 0
                  ? `${Number(result.first_drum_sec ?? result.first_kick_sec).toFixed(4)}s`
                  : '—'
              }
            />
            <Stat
              label="网格锚点"
              value={
                (result.grid_anchor_sec ?? result.anchor_sec ?? 0) > 0
                  ? `${Number(result.grid_anchor_sec ?? result.anchor_sec).toFixed(4)}s`
                  : '—'
              }
            />
            <Stat label="锚点/拍数" value={String(result.beat_count)} />
          </dl>

          <button
            type="button"
            onClick={onDownload}
            disabled={downloading}
            className="inline-flex rounded-xl border border-[var(--mint-dim)] px-4 py-2.5 text-sm font-semibold text-[var(--mint)] transition hover:bg-[color-mix(in_oklab,var(--mint)_12%,transparent)] disabled:opacity-60"
          >
            {downloading ? '正在打包下载…' : `下载 ${result.filename}`}
          </button>
        </section>
      )}

      <footer className="mt-auto pt-12 text-xs text-[color-mix(in_oklab,var(--sand)_40%,transparent)]">
        齐了么 · Rekordbox 用 Normal，并按文件名里的 BPM 手动输入检查网格；整体偏移只挪第一拍
      </footer>
    </div>
  )
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl bg-[var(--panel-2)] px-3 py-2.5">
      <dt className="text-[11px] tracking-wide text-[color-mix(in_oklab,var(--sand)_50%,transparent)] uppercase">
        {label}
      </dt>
      <dd className="mt-1 font-semibold text-[var(--sand)]">{value}</dd>
    </div>
  )
}

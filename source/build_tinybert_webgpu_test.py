#!/usr/bin/env python3
"""从当前线上 SizePrint.html 复制一份 TinyBERT-4L-312D 浏览器延迟测试页，不改正式页。"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "SizePrint" / "SizePrint.html"
OUT = HERE.parents[1] / "SizePrint" / "SizePrint_TinyBERT_WebGPU_test.html"

TEST_SCRIPT = r'''
<script type="module">
(async function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const els = {
    form: $('weighForm'), input: $('answerInput'), taShell: $('taShell'),
    charCount: $('charCount'), clearBtn: $('clearBtn'), weighBtn: $('weighBtn'),
    weighBtnText: $('weighBtnText'), reading: $('reading'), resultNum: $('resultNum'),
    resultUnit: $('resultUnit'), resultRangeShort: $('resultRangeShort'),
    readIndex: $('readIndex'), rulerBars: $('rulerBars'), rulerMarker: $('rulerMarker'),
    factRange: $('factRange'), factBucket: $('factBucket'), factLen: $('factLen'),
    factMae: $('factMae'), engineStatus: $('engineStatus'), copyBtn: $('copyBtn'), backendSwitch: $('backendSwitch'),
    sampleBtns: Array.from(document.querySelectorAll('.sample-chip')),
    navLinks: Array.from(document.querySelectorAll('.nav-link'))
  };
  const samplesNode = $('sample-data');
  const SAMPLES = samplesNode ? JSON.parse(samplesNode.textContent) : {};
  const MODEL_ID = 'onnx-community/TinyBERT_General_4L_312D-ONNX';
  const MAX_LENGTH = 512;
  const HOSTS = ['https://hf-mirror.com', 'https://huggingface.co'];
  const LIB_URLS = [
    'https://jsd.onmicrosoft.cn/npm/@huggingface/transformers@3.7.2',
    'https://cdn.jsdmirror.com/npm/@huggingface/transformers@3.7.2',
    'https://fastly.jsdelivr.net/npm/@huggingface/transformers@3.7.2',
    'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.2',
    'https://unpkg.com/@huggingface/transformers@3.7.2'
  ];

  const N_BARS = 28;
  const bars = [];
  let tokenizer = null;
  let model = null;
  let loadInfo = { ms: 0, host: '', bytes: 0, failed: false, device: 'wasm' };
  const forceWasm = new URLSearchParams(location.search).get('backend') === 'wasm';
  let backend = 'WASM';
  let loadDevice = 'wasm';
  let webgpuNote = '';
  let weighCount = 0;
  let weighing = false;
  let lastResult = null;
  let loadStatusBase = 'LOADING TINYBERT';
  const loadStartedAt = performance.now();

  function importWithTimeout(url, timeoutMs) {
    return new Promise((resolve, reject) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (!settled) { settled = true; reject(new Error('CDN timeout: ' + url)); }
      }, timeoutMs);
      import(url).then((mod) => {
        if (!settled) { settled = true; clearTimeout(timer); resolve(mod); }
      }).catch((err) => {
        if (!settled) { settled = true; clearTimeout(timer); reject(err); }
      });
    });
  }

  function setBars(active) {
    bars.forEach((b, i) => {
      b.classList.toggle('past', i < active);
      b.classList.toggle('active', i === active);
    });
  }
  for (let i = 0; i < N_BARS; i++) {
    const x = (i - 11.5) / 7.2;
    const bell = Math.exp(-x * x);
    const ripple = 0.12 * Math.sin(i * 1.7);
    const h = 16 + 66 * bell + 5 * ripple;
    const bar = document.createElement('i');
    bar.style.height = Math.max(14, Math.min(88, h)).toFixed(1) + '%';
    els.rulerBars.appendChild(bar);
    bars.push(bar);
  }

  function setCharCount() { els.charCount.textContent = String(Array.from(els.input.value).length); }
  function setSampleActive(key) { els.sampleBtns.forEach((b) => b.classList.toggle('is-active', b.dataset.sample === key)); }
  function mb(n) { return (n / 1048576).toFixed(1); }

  function setLoadingUI(p) {
    if (!p || !p.total) return;
    if (p.file && !/model_quantized|model_fp16|model\.onnx/i.test(p.file)) return;
    const pct = Math.max(0, Math.min(100, Math.round(Number(p.progress || 0))));
    const dname = loadDevice === 'webgpu' ? 'WebGPU' : 'WASM';
    loadStatusBase = pct >= 100
      ? 'LOADING TINYBERT · 100% · 正在初始化 ' + dname
      : 'LOADING TINYBERT · ' + dname + ' · ' + pct + '% · ' + mb(p.loaded || 0) + '/' + mb(p.total) + 'MB';
    els.engineStatus.textContent = loadStatusBase;
    els.weighBtnText.textContent = '加载模型 ' + pct + '%';
  }

  async function loadForBackend(TF, device, dtype) {
    let lastError = null;
    loadDevice = device;
    for (const host of HOSTS) {
      try {
        TF.env.remoteHost = host + '/';
        model = null; tokenizer = null;
        const t0 = performance.now();
        tokenizer = await TF.AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: (p) => setLoadingUI(p) });
        model = await TF.AutoModel.from_pretrained(MODEL_ID, { dtype, device, progress_callback: (p) => setLoadingUI(p) });
        loadInfo.ms = Math.round(performance.now() - t0);
        loadInfo.host = host;
        loadInfo.device = device;
        return true;
      } catch (err) {
        lastError = err;
        console.warn('TinyBERT load failed', device, host, err);
      }
    }
    throw lastError || new Error('TinyBERT load failed');
  }

  async function loadEngine() {
    loadInfo.failed = false;
    els.weighBtn.disabled = true;
    els.weighBtnText.textContent = '加载模型中';
    let TF = null;
    let lastError = null;
    for (let i = 0; i < LIB_URLS.length; i++) {
      const url = LIB_URLS[i];
      let hostname = url;
      try { hostname = new URL(url).hostname; } catch (e) {}
      loadStatusBase = 'LOADING RUNTIME ' + (i + 1) + '/' + LIB_URLS.length + ' · ' + hostname;
      els.engineStatus.textContent = loadStatusBase;
      try { TF = await importWithTimeout(url, 15000); break; }
      catch (err) { lastError = err; console.warn('transformers.js load failed', url, err); }
    }
    if (!TF) throw lastError || new Error('transformers.js not available');

    TF.env.allowLocalModels = false;
    TF.env.useBrowserCache = true;

    let webgpuErr = null;
    const canTryWebGPU = !forceWasm && !!navigator.gpu;
    if (canTryWebGPU) {
      try {
        loadStatusBase = 'LOADING TINYBERT · 检查 WebGPU';
        els.engineStatus.textContent = loadStatusBase;
        const adapter = await navigator.gpu.requestAdapter();
        if (!adapter) throw new Error('没有 WebGPU 适配器');
        loadStatusBase = 'LOADING TINYBERT · WebGPU fp16';
        els.engineStatus.textContent = loadStatusBase;
        await loadForBackend(TF, 'webgpu', 'fp16');
        backend = 'WEBGPU';
      } catch (err) {
        webgpuErr = err;
        console.warn('WebGPU path failed, fallback to WASM:', err);
        model = null; tokenizer = null;
      }
    } else {
      webgpuNote = forceWasm ? '（手动 WASM）' : '（无 WebGPU）';
    }

    if (!model) {
      loadDevice = 'wasm';
      loadStatusBase = 'LOADING TINYBERT · WASM q8' + (webgpuErr ? '（WebGPU 失败回退）' : '');
      els.engineStatus.textContent = loadStatusBase;
      await loadForBackend(TF, 'wasm', 'q8');
      backend = 'WASM';
    }

    loadInfo.failed = false;
    loadStatusBase = 'TINYBERT READY';
    els.weighBtn.disabled = false;
    els.weighBtnText.textContent = '开始称重';
    const backendLabel = backend === 'WEBGPU' ? 'WebGPU' : ('WASM' + webgpuNote);
    els.engineStatus.textContent = 'TINYBERT READY · ' + backendLabel + ' · 加载 ' + (loadInfo.ms / 1000).toFixed(1) + 's';
    els.resultRangeShort.textContent = '模型已加载，粘贴文本后开始测速';
    els.factRange.textContent = (loadInfo.ms / 1000).toFixed(1) + ' s';
    els.factBucket.textContent = backend === 'WEBGPU' ? '28.6 MB' : '14.5 MB';
    els.factMae.textContent = backend === 'WEBGPU' ? 'WebGPU' : 'WASM / CPU';
    if (els.backendSwitch && navigator.gpu) {
      els.backendSwitch.style.display = 'inline-block';
      els.backendSwitch.textContent = backend === 'WEBGPU' ? '切到 WASM 对比' : '再试 WebGPU';
    }
    return;
  }

  function setFailure(err) {
    loadInfo.failed = true;
    weighing = false;
    els.reading.classList.remove('is-weighing');
    els.weighBtn.disabled = false;
    els.weighBtnText.textContent = '重试加载';
    els.engineStatus.textContent = 'TINYBERT LOAD FAILED';
    if (els.backendSwitch) els.backendSwitch.style.display = 'none';
    els.resultRangeShort.textContent = String(err && err.message ? err.message : err).slice(0, 90);
    els.resultNum.textContent = '—';
    els.resultUnit.textContent = '';
    console.error(err);
  }

  async function runWeigh() {
    if (weighing) return;
    if (!model || !tokenizer) {
      if (loadInfo.failed) {
        try { await loadEngine(); } catch (err) { setFailure(err); }
      }
      return;
    }
    const text = els.input.value.trim();
    if (!text) {
      els.taShell.classList.remove('is-error');
      void els.taShell.offsetWidth;
      els.taShell.classList.add('is-error');
      els.engineStatus.textContent = 'PASTE TEXT FIRST';
      els.input.focus();
      window.setTimeout(() => els.taShell.classList.remove('is-error'), 1400);
      return;
    }

    weighing = true;
    els.weighBtn.disabled = true;
    els.weighBtnText.textContent = 'TinyBERT 推理中';
    els.reading.classList.add('is-weighing');
    els.engineStatus.textContent = 'RUNNING TINYBERT · ' + (loadInfo.device === 'webgpu' ? 'WEBGPU' : 'WASM') + ' 推理';
    els.resultRangeShort.textContent = '推理中（页面可能会卡住，这就是测试内容）';
    setSampleActive(null);
    await new Promise((r) => setTimeout(r, 40));

    try {
      const t0 = performance.now();
      const inputs = tokenizer(text, { truncation: true, max_length: MAX_LENGTH, padding: true });
      const seqLen = inputs.input_ids && inputs.input_ids.dims ? inputs.input_ids.dims[1] : 0;
      const out = await model(inputs);
      const logits = out.last_hidden_state || out;
      const totalMs = performance.now() - t0;
      const sec = totalMs / 1000;
      weighCount += 1;
      lastResult = { sec, ms: totalMs, tokens: seqLen, dims: logits && logits.dims ? logits.dims.join('x') : '' };

      els.readIndex.textContent = 'NO. ' + String(weighCount).padStart(3, '0');
      els.resultNum.textContent = sec.toFixed(2);
      els.resultUnit.textContent = 's';
      els.resultRangeShort.textContent = '推理 ' + Math.round(totalMs) + ' ms · ' + seqLen + ' tokens · ' + (logits && logits.dims ? logits.dims.join('×') : 'hidden');
      els.factRange.textContent = (loadInfo.ms / 1000).toFixed(1) + ' s';
      els.factBucket.textContent = loadInfo.device === 'webgpu' ? '28.6 MB' : '14.5 MB';
      els.factLen.textContent = seqLen + ' tok';
      els.factMae.textContent = loadInfo.device === 'webgpu' ? 'WebGPU' : 'WASM / CPU';
      els.engineStatus.textContent = 'DONE · ' + Math.round(totalMs) + ' ms · ' + seqLen + ' TOK · ' + (loadInfo.device === 'webgpu' ? 'WEBGPU' : 'WASM') +
        (loadInfo.host.indexOf('hf-mirror') >= 0 ? ' · MIRROR' : ' · HF');
      const pos = Math.max(0.04, Math.min(0.96, sec / 10));
      els.rulerMarker.style.left = (pos * 100).toFixed(1) + '%';
      setBars(Math.round(pos * (N_BARS - 1)));
    } catch (err) {
      console.error(err);
      els.engineStatus.textContent = 'TINYBERT INFER ERROR';
      els.resultRangeShort.textContent = String(err && err.message ? err.message : err).slice(0, 90);
      els.resultNum.textContent = '—';
      els.resultUnit.textContent = '';
    } finally {
      weighing = false;
      els.weighBtn.disabled = false;
      els.weighBtnText.textContent = '再称一次';
      els.reading.classList.remove('is-weighing');
    }
  }

  function loadSample(key) {
    if (!(key in SAMPLES)) return;
    els.input.value = SAMPLES[key];
    setSampleActive(key);
    setCharCount();
  }

  els.sampleBtns.forEach((btn) => btn.addEventListener('click', () => loadSample(btn.dataset.sample)));
  els.input.addEventListener('input', () => { setCharCount(); setSampleActive(null); });
  els.clearBtn.addEventListener('click', () => {
    els.input.value = '';
    setSampleActive(null);
    setCharCount();
    els.resultNum.textContent = '—';
    els.resultUnit.textContent = '';
    els.resultRangeShort.textContent = model ? '模型已加载，粘贴文本后开始测速' : '模型加载中…';
    els.factRange.textContent = loadInfo.ms ? (loadInfo.ms / 1000).toFixed(1) + ' s' : '—';
    els.factBucket.textContent = model ? (loadInfo.device === 'webgpu' ? '28.6 MB' : '14.5 MB') : '—';
    els.factLen.textContent = '—';
    els.factMae.textContent = model ? (loadInfo.device === 'webgpu' ? 'WebGPU' : 'WASM / CPU') : '—';
    els.engineStatus.textContent = model ? 'TINYBERT READY · ' + (loadInfo.device === 'webgpu' ? 'WebGPU' : 'WASM' + webgpuNote) + ' · 只看延迟' : 'LOADING TINYBERT';
    els.input.focus();
  });
  if (els.backendSwitch) {
    els.backendSwitch.addEventListener('click', () => {
      const p = new URLSearchParams(location.search);
      p.set('backend', backend === 'WEBGPU' ? 'wasm' : 'webgpu');
      location.search = p.toString();
    });
  }
  els.form.addEventListener('submit', (e) => { e.preventDefault(); runWeigh(); });
  els.input.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); runWeigh(); }
  });
  els.copyBtn.addEventListener('click', async () => {
    if (!lastResult) {
      els.copyBtn.textContent = '先测一次';
      window.setTimeout(() => { els.copyBtn.textContent = '复制耗时'; }, 1200);
      return;
    }
    const line = 'SizePrint TinyBERT 延迟测试（' + (loadInfo.device === 'webgpu' ? 'WebGPU' : 'WASM') + '）：推理 ' + lastResult.sec.toFixed(2) + 's，输入 ' + lastResult.tokens + ' tokens；加载 ' + (loadInfo.ms / 1000).toFixed(1) + 's。';
    try { await navigator.clipboard.writeText(line); }
    catch (err) {
      const ta = document.createElement('textarea');
      ta.value = line; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch (e2) {}
      document.body.removeChild(ta);
    }
    els.copyBtn.textContent = '已复制';
    window.setTimeout(() => { els.copyBtn.textContent = '复制耗时'; }, 1300);
  });

  setInterval(() => {
    if (model || loadInfo.failed) return;
    const elapsed = Math.round((performance.now() - loadStartedAt) / 1000);
    if (elapsed > 3) {
      const extra = elapsed > 180 && loadStatusBase.indexOf('WASM') >= 0
        ? ' · 还在初始化，可继续等或刷新'
        : '';
      els.engineStatus.textContent = loadStatusBase + ' · ' + elapsed + 's' + extra;
    }
  }, 1000);

  setCharCount();
  loadSample('dialogue');
  try { await loadEngine(); } catch (err) { setFailure(err); }
})();
</script>
'''


def main():
    html = SRC.read_text(encoding="utf-8")
    # 去掉旧模型权重、词表、模型元数据和旧推理脚本
    for pat in [
        r'<script id="model-data" type="application/json">.*?</script>\s*',
        r'<script id="vocab-data" type="application/json">.*?</script>\s*',
        r'<script id="v7-weights" type="text/plain">.*?</script>\s*',
    ]:
        html, n = re.subn(pat, "", html, count=1, flags=re.S)
        assert n == 1, pat
    html, n = re.subn(
        r'<script>\s*/\* SizePrint V7 浏览器推理.*?</script>\s*</body>',
        TEST_SCRIPT.strip() + "\n</body>",
        html, count=1, flags=re.S
    )
    assert n == 1, "old runtime script not found"

    replacements = [
        ("<title>SizePrint V7 — 给回答称个重量</title>", "<title>SizePrint × TinyBERT — WebGPU 加速测试</title>"),
        ("<meta name=\"description\" content=\"SizePrint 参数称重器：粘贴一段最终回答，估算它背后的模型参数量。\">",
         "<meta name=\"description\" content=\"SizePrint TinyBERT-4L-312D 浏览器延迟测试版：只看加载与推理卡不卡。\">"),
        ('<span>V7 NEURAL</span><span>1.98M PARAMS</span><span>LOCAL INFERENCE</span>',
         '<span>TINYBERT</span><span>14.5M PARAMS</span><span>WASM TEST</span>'),
        ('<p class="lede">只读最终回答。不聊天，不续写，<br>只从写法里找参数指纹。</p>',
         '<p class="lede">TinyBERT 延迟测试版：优先 WebGPU，失败自动回退 WASM。<br>权重未训练成本任务头，只看加载和推理速度。</p>'),
        ('<span>估算总参数</span>', '<span>单次推理耗时</span>'),
        ('<div class="fact"><span>估计区间</span><b id="factRange">—</b></div>',
         '<div class="fact"><span>首次加载</span><b id="factRange">—</b></div>'),
        ('<div class="fact"><span>所在档位</span><b id="factBucket">—</b></div>',
         '<div class="fact"><span>模型体积</span><b id="factBucket">—</b></div>'),
        ('<div class="fact"><span>文本长度</span><b id="factLen">—</b></div>',
         '<div class="fact"><span>输入长度</span><b id="factLen">—</b></div>'),
        ('<div class="fact"><span>验证误差</span><b id="factMae">—</b></div>',
         '<div class="fact"><span>运行设备</span><b id="factMae">—</b></div>'),
        ('<span id="engineStatus">READY / V7 NEURAL</span>', '<span id="engineStatus">LOADING TINYBERT</span>'),
        ('<span class="status-line"><i aria-hidden="true"></i><span id="engineStatus">LOADING TINYBERT</span></span>',
         '<span class="status-line"><i aria-hidden="true"></i><span id="engineStatus">LOADING TINYBERT</span></span><button id="backendSwitch" type="button" style="display:none;border:1px solid var(--line-strong);background:transparent;font:500 9px/1 var(--font-mono);padding:4px 8px;color:var(--ink);cursor:pointer;">切到 WASM 对比</button>'),
        ('<button class="copy-btn" id="copyBtn" type="button">复制读数</button>',
         '<button class="copy-btn" id="copyBtn" type="button">复制耗时</button>'),
        ('<div class="head-status"><i aria-hidden="true"></i><span>V7&nbsp;NEURAL</span></div>',
         '<div class="head-status"><i aria-hidden="true"></i><span>TINYBERT&nbsp;TEST</span></div>'),
        ('content: "V7";', 'content: "RB";'),
    ]
    for old, new in replacements:
        if old not in html:
            print("WARN not found:", old[:80])
        html = html.replace(old, new, 1)

    OUT.write_text(html, encoding="utf-8")
    print("wrote", OUT, f"{OUT.stat().st_size/1024:.1f} KiB")


if __name__ == "__main__":
    main()

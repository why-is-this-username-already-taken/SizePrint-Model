#!/usr/bin/env python3
"""从当前线上 SizePrint.html 复制一份 DeBERTa-v3-xsmall 浏览器延迟测试页，不改正式页。"""
from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "SizePrint" / "SizePrint.html"
OUT = HERE.parents[1] / "SizePrint" / "SizePrint_DeBERTa_test.html"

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
    factMae: $('factMae'), engineStatus: $('engineStatus'), copyBtn: $('copyBtn'),
    sampleBtns: Array.from(document.querySelectorAll('.sample-chip')),
    navLinks: Array.from(document.querySelectorAll('.nav-link'))
  };
  const samplesNode = $('sample-data');
  const SAMPLES = samplesNode ? JSON.parse(samplesNode.textContent) : {};
  const MODEL_ID = 'onnx-community/nli-deberta-v3-xsmall-ONNX';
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
  let loadInfo = { ms: 0, host: '', bytes: 0, failed: false };
  let weighCount = 0;
  let weighing = false;
  let lastResult = null;
  let loadStatusBase = 'LOADING DEBERTA';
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
    if (p.file && !/model_quantized|model\.onnx/i.test(p.file)) return;
    const pct = Math.max(0, Math.min(100, Math.round(Number(p.progress || 0))));
    const text = pct >= 100
      ? 'LOADING DEBERTA · 100% · 正在初始化 WASM（停住几分钟是正常）'
      : 'LOADING DEBERTA · ' + pct + '% · ' + mb(p.loaded || 0) + '/' + mb(p.total) + 'MB';
    els.engineStatus.textContent = text;
    els.weighBtnText.textContent = '加载模型 ' + pct + '%';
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

    for (const host of HOSTS) {
      try {
        TF.env.remoteHost = host + '/';
        const t0 = performance.now();
        const onProgress = (p) => setLoadingUI(p);
        tokenizer = await TF.AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: onProgress });
        model = await TF.AutoModelForSequenceClassification.from_pretrained(MODEL_ID, {
          dtype: 'q8', device: 'wasm', progress_callback: onProgress
        });
        loadInfo.ms = Math.round(performance.now() - t0);
        loadInfo.host = host;
        loadInfo.failed = false;
        loadStatusBase = 'DEBERTA-XSMALL READY';
        els.weighBtn.disabled = false;
        els.weighBtnText.textContent = '开始称重';
        els.engineStatus.textContent = 'DEBERTA-XSMALL READY · 加载 ' + (loadInfo.ms / 1000).toFixed(1) + 's · 只看延迟';
        els.resultRangeShort.textContent = '模型已加载，粘贴文本后开始测速';
        els.factRange.textContent = (loadInfo.ms / 1000).toFixed(1) + ' s';
        els.factBucket.textContent = '91 MB';
        return;
      } catch (err) {
        lastError = err;
        console.warn('DeBERTa load failed from', host, err);
      }
    }
    throw lastError || new Error('DeBERTa load failed');
  }

  function setFailure(err) {
    loadInfo.failed = true;
    weighing = false;
    els.reading.classList.remove('is-weighing');
    els.weighBtn.disabled = false;
    els.weighBtnText.textContent = '重试加载';
    els.engineStatus.textContent = 'DEBERTA LOAD FAILED';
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
    els.weighBtnText.textContent = 'DeBERTa 推理中';
    els.reading.classList.add('is-weighing');
    els.engineStatus.textContent = 'RUNNING DEBERTA-XSMALL · 主线程推理';
    els.resultRangeShort.textContent = '推理中（页面可能会卡住，这就是测试内容）';
    setSampleActive(null);
    await new Promise((r) => setTimeout(r, 40));

    try {
      const t0 = performance.now();
      const inputs = tokenizer(text, { truncation: true, max_length: MAX_LENGTH, padding: true });
      const seqLen = inputs.input_ids && inputs.input_ids.dims ? inputs.input_ids.dims[1] : 0;
      const out = await model(inputs);
      const logits = out.logits || out;
      const totalMs = performance.now() - t0;
      const sec = totalMs / 1000;
      weighCount += 1;
      lastResult = { sec, ms: totalMs, tokens: seqLen, dims: logits && logits.dims ? logits.dims.join('x') : '' };

      els.readIndex.textContent = 'NO. ' + String(weighCount).padStart(3, '0');
      els.resultNum.textContent = sec.toFixed(2);
      els.resultUnit.textContent = 's';
      els.resultRangeShort.textContent = '推理 ' + Math.round(totalMs) + ' ms · ' + seqLen + ' tokens · ' + (logits && logits.dims ? 'logits ' + logits.dims.join('×') : 'logits');
      els.factRange.textContent = (loadInfo.ms / 1000).toFixed(1) + ' s';
      els.factBucket.textContent = '91 MB';
      els.factLen.textContent = seqLen + ' tok';
      els.factMae.textContent = 'WASM / CPU';
      els.engineStatus.textContent = 'DONE · ' + Math.round(totalMs) + ' ms · ' + seqLen + ' TOK' +
        (loadInfo.host.indexOf('hf-mirror') >= 0 ? ' · MIRROR' : ' · HF');
      const pos = Math.max(0.04, Math.min(0.96, sec / 10));
      els.rulerMarker.style.left = (pos * 100).toFixed(1) + '%';
      setBars(Math.round(pos * (N_BARS - 1)));
    } catch (err) {
      console.error(err);
      els.engineStatus.textContent = 'DEBERTA INFER ERROR';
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
    els.factBucket.textContent = model ? '91 MB' : '—';
    els.factLen.textContent = '—';
    els.factMae.textContent = model ? 'WASM / CPU' : '—';
    els.engineStatus.textContent = model ? 'DEBERTA-XSMALL READY · 只看延迟' : 'LOADING DEBERTA';
    els.input.focus();
  });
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
    const line = 'SizePrint DeBERTa-v3-xsmall 延迟测试：推理 ' + lastResult.sec.toFixed(2) + 's，输入 ' + lastResult.tokens + ' tokens；首次加载 ' + (loadInfo.ms / 1000).toFixed(1) + 's。权重未训练，读数不是参数量。';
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
        ("<title>SizePrint V7 — 给回答称个重量</title>", "<title>SizePrint × DeBERTa-v3-xsmall — 浏览器延迟测试</title>"),
        ("<meta name=\"description\" content=\"SizePrint 参数称重器：粘贴一段最终回答，估算它背后的模型参数量。\">",
         "<meta name=\"description\" content=\"SizePrint DeBERTa-v3-xsmall 浏览器延迟测试版：只看加载与推理卡不卡。\">"),
        ('<span>V7 NEURAL</span><span>1.98M PARAMS</span><span>LOCAL INFERENCE</span>',
         '<span>DEBERTA-V3-XSMALL</span><span>70M PARAMS</span><span>WASM TEST</span>'),
        ('<p class="lede">只读最终回答。不聊天，不续写，<br>只从写法里找参数指纹。</p>',
         '<p class="lede">DeBERTa-v3-xsmall 延迟测试版（NLI 微调 ONNX），<br>权重未训练成本任务头，只看卡不卡。首次约 91MB。</p>'),
        ('<span>估算总参数</span>', '<span>单次推理耗时</span>'),
        ('<div class="fact"><span>估计区间</span><b id="factRange">—</b></div>',
         '<div class="fact"><span>首次加载</span><b id="factRange">—</b></div>'),
        ('<div class="fact"><span>所在档位</span><b id="factBucket">—</b></div>',
         '<div class="fact"><span>模型体积</span><b id="factBucket">—</b></div>'),
        ('<div class="fact"><span>文本长度</span><b id="factLen">—</b></div>',
         '<div class="fact"><span>输入长度</span><b id="factLen">—</b></div>'),
        ('<div class="fact"><span>验证误差</span><b id="factMae">—</b></div>',
         '<div class="fact"><span>运行设备</span><b id="factMae">—</b></div>'),
        ('<span id="engineStatus">READY / V7 NEURAL</span>', '<span id="engineStatus">LOADING DEBERTA</span>'),
        ('<button class="copy-btn" id="copyBtn" type="button">复制读数</button>',
         '<button class="copy-btn" id="copyBtn" type="button">复制耗时</button>'),
        ('<div class="head-status"><i aria-hidden="true"></i><span>V7&nbsp;NEURAL</span></div>',
         '<div class="head-status"><i aria-hidden="true"></i><span>DEBERTA&nbsp;TEST</span></div>'),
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

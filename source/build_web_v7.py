#!/usr/bin/env python3
"""把 SizePrint.html 打包为自包含的 V7 单文件网页（词表 + 权重 + JS 运行时全部内联）。"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPORT = HERE / "web_export"
TARGET = HERE.parent.parent / "SizePrint" / "SizePrint.html"
BACKUP = EXPORT / "baseline_SizePrint.html"


UI_JS = r"""
(function () {
  'use strict';

  const MODEL = JSON.parse(document.getElementById('model-data').textContent);
  const VRUNTIME = window.SizePrintV7;
  const SAMPLES = JSON.parse(document.getElementById('sample-data').textContent);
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

  const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const RANGE_FACTOR = Math.pow(10, Number(MODEL.meta && MODEL.meta.mae_log10) || 0.52);

  // 解码内联权重：base64 -> Float32Array
  let runtime = null;
  let initError = '';
  try {
    const b64 = document.getElementById('v7-weights').textContent.trim();
    const binStr = atob(b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    if (bytes.byteLength % 4 !== 0) throw new Error('weights byte length not multiple of 4');
    const weights = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const vocab = JSON.parse(document.getElementById('vocab-data').textContent);
    runtime = VRUNTIME.createRuntime({ meta: MODEL.rawMeta, vocab: vocab, weights: weights });
  } catch (err) {
    initError = String(err && err.message ? err.message : err);
    console.error('SizePrint V7 初始化失败', err);
  }

  const N_BARS = 28;
  let weighCount = 0;
  let current = null;
  let weighing = false;

  const barHeights = [];
  for (let i = 0; i < N_BARS; i++) {
    const x = (i - 11.5) / 7.2;
    const bell = Math.exp(-x * x);
    const ripple = 0.12 * Math.sin(i * 1.7);
    const h = 16 + 66 * bell + 5 * ripple;
    barHeights.push(Math.max(14, Math.min(88, h)));
    const bar = document.createElement('i');
    bar.style.height = h.toFixed(1) + '%';
    els.rulerBars.appendChild(bar);
  }
  const bars = Array.from(els.rulerBars.children);

  function formatCount(n) { return (n || 0).toLocaleString('en-US'); }

  if (MODEL.meta) {
    $('mSamples').textContent = formatCount(MODEL.meta.samples);
    $('mFeatures').textContent = String(MODEL.meta.features);
    $('mMae').textContent = Number(MODEL.meta.mae_log10).toFixed(2);
    $('mWithin').textContent = Math.round(Number(MODEL.meta.within_2x) * 100) + '%';
    els.factMae.textContent = '± ' + Number(MODEL.meta.mae_log10).toFixed(2) + ' dex';
  }

  function predict(text) {
    if (!runtime) throw new Error(initError || 'runtime not ready');
    const res = runtime.predict(text);
    const bestBin = res.binProbs.indexOf(Math.max.apply(null, res.binProbs));
    return {
      paramsB: res.paramsB, log10: res.log10, chars: res.chars,
      matched: res.tokens, tokens: res.tokens, truncated: res.truncated,
      format: res.format, language: res.language, bestBin: bestBin
    };
  }

  function fmtParams(v) {
    if (!isFinite(v) || v <= 0) return { num: '—', unit: '' };
    if (v >= 1000) {
      const t = v / 1000;
      let s = t >= 10 ? t.toFixed(1) : t.toFixed(2);
      s = s.replace(/\.?0+$/, '');
      return { num: s, unit: 'T' };
    }
    if (v >= 100) return { num: String(Math.round(v)), unit: 'B' };
    if (v >= 10) return { num: v.toFixed(1).replace(/\.0$/, ''), unit: 'B' };
    return { num: v.toFixed(2).replace(/\.?0+$/, ''), unit: 'B' };
  }

  function bucketOf(v) {
    if (v < 10) return '10B 以下';
    if (v < 100) return '10B–100B';
    if (v < 1000) return '100B–1T';
    return '1T 以上';
  }

  function setCharCount() { els.charCount.textContent = String(Array.from(els.input.value).length); }
  function setSampleActive(key) { els.sampleBtns.forEach((b) => b.classList.toggle('is-active', b.dataset.sample === key)); }

  function setStatusIdle() {
    els.engineStatus.textContent = runtime ? 'READY / V7 NEURAL' : ('V7 ERROR / ' + (initError || 'LOAD FAILED').slice(0, 40));
  }

  function applyResult(res, instant) {
    current = res;
    const shown = fmtParams(res.paramsB);
    els.resultNum.textContent = shown.num;
    els.resultUnit.textContent = shown.unit;

    const low = fmtParams(res.paramsB / RANGE_FACTOR);
    const high = fmtParams(res.paramsB * RANGE_FACTOR);
    const rangeText = low.num + low.unit + '–' + high.num + high.unit;
    els.factRange.textContent = rangeText;
    els.resultRangeShort.textContent = '区间 ' + rangeText;
    els.factBucket.textContent = bucketOf(res.paramsB);
    els.factLen.textContent = res.chars + ' 字' + (res.chars > 700 ? ' · 截断' : '');

    const pos = Math.max(0, Math.min(1, res.log10 / 4));
    els.rulerMarker.style.left = (pos * 100).toFixed(2) + '%';
    const active = Math.max(0, Math.min(N_BARS - 1, Math.round(pos * (N_BARS - 1))));
    bars.forEach((b, i) => {
      b.classList.toggle('past', i < active);
      b.classList.toggle('active', i === active);
    });

    if (instant || reduceMotion) {
      els.rulerMarker.style.transition = 'none';
      requestAnimationFrame(() => { els.rulerMarker.style.transition = ''; });
    }
    els.engineStatus.textContent = 'READY / V7 NEURAL · ' + res.tokens + ' TOK';
  }

  function weigh(instant) {
    if (weighing) return;
    const text = els.input.value.trim();
    if (!text) {
      els.taShell.classList.remove('is-error');
      void els.taShell.offsetWidth;
      els.taShell.classList.add('is-error');
      els.engineStatus.textContent = 'PASTE AN ANSWER FIRST';
      els.input.focus();
      window.setTimeout(() => els.taShell.classList.remove('is-error'), 1400);
      return;
    }
    if (!runtime) {
      els.engineStatus.textContent = 'V7 LOAD FAILED';
      return;
    }

    let res;
    try { res = predict(text); }
    catch (err) {
      console.error(err);
      els.engineStatus.textContent = 'V7 INFER ERROR';
      return;
    }
    weighCount += 1;
    els.readIndex.textContent = 'NO. ' + String(weighCount).padStart(3, '0');
    setCharCount();

    if (instant || reduceMotion) { applyResult(res, true); return; }

    weighing = true;
    els.weighBtn.disabled = true;
    els.weighBtnText.textContent = '正在称重';
    els.reading.classList.add('is-weighing');
    els.engineStatus.textContent = 'SCANNING TOKENS';
    setSampleActive(null);

    let frame = 0;
    const totalFrames = 11;
    const scramble = window.setInterval(() => {
      frame += 1;
      const r = Math.random();
      const num = (0.8 + r * 8.8).toFixed(1);
      els.resultNum.textContent = num;
      els.resultUnit.textContent = r > 0.58 ? 'T' : 'B';
      const fakePos = 8 + Math.random() * 84;
      els.rulerMarker.style.left = fakePos.toFixed(1) + '%';
      const fakeActive = Math.round(fakePos / 100 * (N_BARS - 1));
      bars.forEach((b, i) => {
        b.classList.toggle('past', i < fakeActive);
        b.classList.toggle('active', i === fakeActive);
      });
      if (frame >= totalFrames) {
        window.clearInterval(scramble);
        weighing = false;
        els.weighBtn.disabled = false;
        els.weighBtnText.textContent = '开始称重';
        els.reading.classList.remove('is-weighing');
        applyResult(res, false);
      }
    }, 58);
  }

  function loadSample(key) {
    if (!(key in SAMPLES)) return;
    els.input.value = SAMPLES[key];
    setSampleActive(key);
    setCharCount();
  }

  els.sampleBtns.forEach((btn) => {
    btn.addEventListener('click', () => { loadSample(btn.dataset.sample); weigh(false); });
  });
  els.input.addEventListener('input', () => {
    setCharCount();
    setSampleActive(null);
    if (els.engineStatus.textContent === 'PASTE AN ANSWER FIRST') setStatusIdle();
  });
  els.clearBtn.addEventListener('click', () => {
    els.input.value = '';
    setSampleActive(null);
    setCharCount();
    current = null;
    els.resultNum.textContent = '—';
    els.resultUnit.textContent = '';
    els.resultRangeShort.textContent = '等待一段回答';
    els.factRange.textContent = '—';
    els.factBucket.textContent = '—';
    els.factLen.textContent = '—';
    setStatusIdle();
    els.input.focus();
  });
  els.form.addEventListener('submit', (e) => { e.preventDefault(); weigh(false); });
  els.input.addEventListener('keydown', (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); weigh(false); }
  });
  els.copyBtn.addEventListener('click', async () => {
    if (!current) {
      els.copyBtn.textContent = '先称一次';
      window.setTimeout(() => { els.copyBtn.textContent = '复制读数'; }, 1400);
      return;
    }
    const n = fmtParams(current.paramsB);
    const lo = fmtParams(current.paramsB / RANGE_FACTOR);
    const hi = fmtParams(current.paramsB * RANGE_FACTOR);
    const line = 'SizePrint 估算：' + n.num + n.unit + '（区间 ' + lo.num + lo.unit + '–' + hi.num + hi.unit + '，V7 神经网络读数）';
    try { await navigator.clipboard.writeText(line); }
    catch (err) {
      const ta = document.createElement('textarea');
      ta.value = line; ta.style.position = 'fixed'; ta.style.opacity = '0';
      document.body.appendChild(ta); ta.select();
      try { document.execCommand('copy'); } catch (e2) {}
      document.body.removeChild(ta);
    }
    els.copyBtn.textContent = '已复制';
    window.setTimeout(() => { els.copyBtn.textContent = '复制读数'; }, 1500);
  });

  if ('IntersectionObserver' in window) {
    const map = new Map();
    els.navLinks.forEach((a) => map.set(a.getAttribute('href').slice(1), a));
    const obs = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        const link = map.get(entry.target.id);
        if (!link) return;
        els.navLinks.forEach((a) => a.classList.toggle('is-active', a === link));
      });
    }, { rootMargin: '-35% 0px -55% 0px', threshold: 0 });
    ['scale', 'method', 'engine'].forEach((id) => { const node = document.getElementById(id); if (node) obs.observe(node); });
  }

  setStatusIdle();
  loadSample('dialogue');
  weigh(true);
})();
""".strip()


def main():
    if not BACKUP.exists():
        BACKUP.write_text(TARGET.read_text(encoding="utf-8"), encoding="utf-8")
    html = BACKUP.read_text(encoding="utf-8")

    meta = json.loads((EXPORT / "meta.json").read_text(encoding="utf-8"))
    vocab = json.loads((EXPORT / "vocab.json").read_text(encoding="utf-8"))
    weight_b64 = base64.b64encode((EXPORT / "weights.bin").read_bytes()).decode("ascii")
    runtime = (HERE / "v7_runtime.js").read_text(encoding="utf-8")
    runtime = runtime.replace("</", "<\\/")  # 防止脚本提前闭合（若代码里出现）

    model_json = {
        "meta": meta["webMeta"],
        "rawMeta": meta,
    }
    model_json_text = json.dumps(model_json, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    vocab_json_text = json.dumps(vocab, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

    data_block = (
        f'<script id="model-data" type="application/json">{model_json_text}</script>\n'
        f'<script id="vocab-data" type="application/json">{vocab_json_text}</script>\n'
        f'<script id="v7-weights" type="text/plain">{weight_b64}</script>'
    )
    html, n1 = re.subn(r'<script id="model-data" type="application/json">.*?</script>', lambda m: data_block, html, count=1, flags=re.S)
    assert n1 == 1

    # 正文文案更新
    replacements = [
        ('<title>SizePrint — 给回答称个重量</title>', '<title>SizePrint V7 — 给回答称个重量</title>'),
        ('<span>BASELINE&nbsp;v0.1</span>', '<span>V7&nbsp;NEURAL</span>'),
        ('<div class="fact"><span>基线误差</span><b id="factMae">—</b></div>', '<div class="fact"><span>验证误差</span><b id="factMae">—</b></div>'),
        ('<span id="engineStatus">READY / HASHED CHAR + RIDGE</span>', '<span id="engineStatus">READY / V7 NEURAL</span>'),
        ('<span>基线读数，仅反映文本信号</span>', '<span>V7 神经网络读数，仅反映文本信号</span>'),
        ('<p>同一段回答，不同模型会留下不同的节奏、格式和用词习惯。SizePrint 把最终回答切成 2–4 个字符的小碎片，再看这些碎片在参数规模上指向哪里。</p>',
         '<p>同一段回答，不同模型会留下不同的节奏、格式和用词习惯。SizePrint V7 把最终回答切成 Token，用一层小卷积看相邻字符的搭配，再从文本写法里估算参数规模。</p>'),
        ('<p>把文本拆成 2–4 字符片段，哈希进 2,048 个特征桶，再做 L2 归一化。它看的不是内容对错，而是写法留下的统计痕迹。</p>',
         '<p>按 v6 词表切成单字/字节级 Token（词表 17,781 项），取头 500 字 + 尾 200 字，再提取长度、格式、语言等 24 维结构特征。</p>'),
        ('<h3>回归称重</h3>', '<h3>神经网络称重</h3>'),
        ('<p>Ridge 模型把特征映射到 log10(参数量)，再还原成 B 或 T。输出一个数，不写解释，不猜模型名。</p>',
         '<p>V7 用 104 维词嵌入 + 深度可分离卷积 + 头尾池化 + MLP，同时预测 12 个参数档位和档内位置，合成 log10(参数量)，再还原成 B 或 T。</p>'),
        ('<span class="issue light">BASELINE — NOT A CHATBOT</span>', '<span class="issue light">V7 NEURAL — NOT A CHATBOT</span>'),
        ('<h2>特征基线 <span>v0.1</span></h2>', '<h2>V7 神经网络 <span>v7.2</span></h2>'),
        ('<p class="engine-copy">它现在还很轻，只够回答一件事：这段文字里，有没有参数规模的信号。</p>',
         '<p class="engine-copy">不到 2M 参数的小模型，直接在你的浏览器里本地推理：词嵌入 → 局部卷积 → 头尾池化 → MLP。</p>'),
        ('<div class="metrics" aria-label="模型基线指标">', '<div class="metrics" aria-label="V7 模型指标">'),
        ('<div class="metric"><span>训练样本</span><b id="mSamples">50,000</b><small>answers</small></div>',
         '<div class="metric"><span>训练样本</span><b id="mSamples">664,340</b><small>answers</small></div>'),
        ('<div class="metric"><span>文本特征</span><b id="mFeatures">2,048</b><small>hashed 2–4 grams</small></div>',
         '<div class="metric"><span>模型参数</span><b id="mFeatures">1.98M</b><small>total params</small></div>'),
        ('<div class="metric"><span>平均误差</span><b id="mMae">0.53</b><small>log10 MAE</small></div>',
         '<div class="metric"><span>平均误差</span><b id="mMae">0.52</b><small>log10 MAE</small></div>'),
        ('<div class="metric"><span>两倍内命中</span><b id="mWithin">37%</b><small>within 2×</small></div>',
         '<div class="metric"><span>两倍内命中</span><b id="mWithin">37%</b><small>within 2×</small></div>'),
        ('<p><strong>怎么读这个数：</strong>它不是型号鉴定，也不代表模型“真实大小”的最终答案。特征基线只说明文本里确实有弱信号，后续还要靠更完整的模型把误差压下去。</p>',
         '<p><strong>怎么读这个数：</strong>它不是型号鉴定，也不代表模型“真实大小”的最终答案。验证集按模型分组且按参数档位分层（73,023 条回答 / 32 个未参与训练的模型），平均误差约 0.52 dex、两倍以内命中约 37%；小模型和超大模型仍是弱项。</p>'),
        ('<div class="engine-pill">HASHED char_wb 2–4 + Ridge</div>',
         '<div class="engine-pill">V7 · v6 Tokenizer + 104d Embedding + Conv + MLP</div>'),
    ]
    for old, new in replacements:
        if old not in html:
            print("WARN not found:", old[:70])
        html = html.replace(old, new, 1)

    ui_block = f'<script>\n{runtime}\n{UI_JS}\n</script>'
    html, n2 = re.subn(r'<script>\n\(function \(\) \{.*?</script>\n</body>', lambda m: ui_block + '\n</body>', html, count=1, flags=re.S)
    assert n2 == 1, n2
    TARGET.write_text(html, encoding="utf-8")
    print("wrote", TARGET, len(html.encode("utf-8")), "bytes", f"{len(html.encode('utf-8'))/1024/1024:.2f} MiB")


if __name__ == "__main__":
    main()
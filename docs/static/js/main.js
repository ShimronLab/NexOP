// NexOP project page interactivity

document.addEventListener('DOMContentLoaded', () => {
  initExplorer();
  initSliders();
  initMetricToggle();
  initCopyBibtex();
  initSchematic();
});

/* ---------------- Sampling-pattern explorer ---------------- */
function initExplorer() {
  const rPills = document.querySelectorAll('[data-r-pill]');
  const tPills = document.querySelectorAll('[data-t-pill]');
  if (!rPills.length) return;

  const masksImg = document.getElementById('explorer-masks');
  const probImg = document.getElementById('explorer-prob');
  const compImg = document.getElementById('explorer-comparison');

  let state = { r: rPills[0].dataset.rPill, t: tPills.length ? tPills[0].dataset.tPill : 't1' };

  function render() {
    if (masksImg) masksImg.src = `static/images/explorer/masks_${state.r}.png`;
    if (probImg) probImg.src = `static/images/explorer/prob_${state.r}_${state.t}.png`;
    if (compImg) compImg.src = `static/images/explorer/comparison_${state.r}.png`;
    // Keep the before/after slider's R in lockstep with the explorer's R selector,
    // including on first render, so they never show two different acceleration factors.
    syncSliderR(state.r);
  }

  rPills.forEach(btn => {
    btn.addEventListener('click', () => {
      rPills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.r = btn.dataset.rPill;
      render();
    });
  });

  tPills.forEach(btn => {
    btn.addEventListener('click', () => {
      tPills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.t = btn.dataset.tPill;
      render();
    });
  });

  render();
}

/* ---------------- Before/after comparison slider ---------------- */
let sliderRState = 'r166'; // overwritten by syncSliderR() as soon as the explorer initializes

function syncSliderR(r) {
  sliderRState = r;
  document.querySelectorAll('.ba-slider').forEach(el => updateSliderImages(el));
}

const COMPARE_LABELS = { poisson: 'Poisson (single acquisition)', target: 'Ground truth' };

function updateSliderImages(container) {
  const compareWith = container.dataset.compare || 'poisson';
  const before = container.querySelector('.ba-before');
  const after = container.querySelector('.ba-after');
  if (before) before.src = `static/images/slider/${sliderRState}_${compareWith}.png`;
  if (after) after.src = `static/images/slider/${sliderRState}_nexop.png`;
  const labelBefore = container.querySelector('.ba-labels span:first-child');
  if (labelBefore) labelBefore.textContent = COMPARE_LABELS[compareWith] || compareWith;
}

function initSliders() {
  document.querySelectorAll('.ba-slider').forEach(container => {
    updateSliderImages(container);
    const handle = container.querySelector('.ba-handle');
    const after = container.querySelector('.ba-after');

    function setPos(clientX) {
      const rect = container.getBoundingClientRect();
      let pct = ((clientX - rect.left) / rect.width) * 100;
      pct = Math.max(0, Math.min(100, pct));
      after.style.clipPath = `inset(0 0 0 ${pct}%)`;
      handle.style.left = `${pct}%`;
    }

    let dragging = false;
    container.addEventListener('pointerdown', e => { dragging = true; container.setPointerCapture(e.pointerId); setPos(e.clientX); });
    container.addEventListener('pointermove', e => { if (dragging) setPos(e.clientX); });
    container.addEventListener('pointerup', () => { dragging = false; });
    container.addEventListener('pointerleave', () => { dragging = false; });

    // compare-target toggle (Poisson vs Target as the "before" image)
    const toggleBtns = document.querySelectorAll(`[data-compare-for="${container.dataset.sliderId}"]`);
    toggleBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        toggleBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        container.dataset.compare = btn.dataset.compareValue;
        updateSliderImages(container);
      });
    });
  });
}

/* ---------------- Quantitative metric toggle ---------------- */
function initMetricToggle() {
  const pills = document.querySelectorAll('[data-metric-pill]');
  const img = document.getElementById('metric-figure-img');
  const caption = document.getElementById('metric-figure-caption');
  if (!pills.length || !img) return;

  const captions = {
    psnr: 'Peak Signal-to-Noise Ratio (higher is better) across acceleration factors R = 5, 6, 9. Error bars show standard deviation across test slices.',
    fsim: 'Feature Similarity Index (higher is better), a perceptual metric sensitive to edge and phase structure.',
    lpips: 'Learned Perceptual Image Patch Similarity (lower is better), a deep-feature-based perceptual distance.'
  };

  pills.forEach(btn => {
    btn.addEventListener('click', () => {
      pills.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const metric = btn.dataset.metricPill;
      img.src = `static/images/results/${metric}_cross.png`;
      if (caption) caption.textContent = captions[metric] || '';
    });
  });
}

/* ---------------- BibTeX copy ---------------- */
function initCopyBibtex() {
  const btn = document.getElementById('copy-bibtex');
  const pre = document.getElementById('bibtex-text');
  if (!btn || !pre) return;
  btn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(pre.textContent.trim());
      const original = btn.textContent;
      btn.textContent = 'Copied!';
      setTimeout(() => { btn.textContent = original; }, 1800);
    } catch (e) {
      btn.textContent = 'Press Ctrl+C';
    }
  });
}

/* ---------------- Hero schematic replay ---------------- */
function initSchematic() {
  const svg = document.getElementById('nexop-schematic');
  if (!svg) return;
  const replay = () => {
    svg.classList.remove('play');
    // force reflow to restart CSS animations
    void svg.getBoundingClientRect();
    svg.classList.add('play');
  };
  const io = new IntersectionObserver(entries => {
    entries.forEach(entry => { if (entry.isIntersecting) replay(); });
  }, { threshold: 0.4 });
  io.observe(svg);
}

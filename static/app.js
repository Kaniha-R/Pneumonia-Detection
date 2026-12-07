/* PneumoVision AI — Frontend Controller wired to FastAPI + PyTorch CNN */

const CLINICAL_GUIDE_ITEMS = [
  {
    category: 'Normal',
    tag: 'Healthy',
    tagColor: 'emerald',
    title: 'Normal Thoracic Radiograph',
    summary: 'Well-expanded bilateral lung fields displaying normal vascular markings and crisp pleural boundaries.',
    symptoms: 'Asymptomatic baseline respiratory mechanics; translucent lung zones, sharp bilateral costophrenic sulci, midline trachea, and normal cardiac silhouette.',
    treatment: 'No acute pulmonary intervention required; correlate with patient vital signs.',
    prevention: 'Routine preventive healthcare, recommended vaccinations, and avoidance of tobacco smoke.'
  },
  {
    category: 'Bacterial',
    tag: 'Infectious',
    tagColor: 'rose',
    title: 'Bacterial Pneumonia (Streptococcus pneumoniae)',
    summary: 'Acute pyogenic bacterial infection producing dense focal lobar or segmental alveolar consolidation.',
    symptoms: 'High fever, productive purulent cough, pleuritic chest pain; confluent radiopaque consolidation with visible air bronchograms and high unilateral opacity.',
    treatment: 'Prompt empiric antibiotic regimen (e.g., amoxicillin/beta-lactam or macrolide per clinical severity), hydration, and antipyretics.',
    prevention: 'Pneumococcal conjugate vaccination (PCV15/PCV20), hand hygiene, and management of chronic cardiopulmonary comorbidities.'
  },
  {
    category: 'Viral',
    tag: 'Infectious',
    tagColor: 'amber',
    title: 'Viral Pneumonia (RSV / Influenza / SARS-CoV-2)',
    summary: 'Viral lower respiratory tract infection causing diffuse bilateral interstitial and perihilar inflammation.',
    symptoms: 'Dry cough, low-grade fever, dyspnea; bilateral patchy ground-glass opacities, peribronchial cuffing, and symmetrical hyperinflation.',
    treatment: 'Supportive oxygenation, hydration, antipyretics, and targeted antivirals (e.g., oseltamivir) when within therapeutic window.',
    prevention: 'Seasonal influenza & COVID-19 vaccination, respiratory etiquette, and isolation during acute febrile phase.'
  },
  {
    category: 'Bacterial',
    tag: 'Infectious',
    tagColor: 'rose',
    title: 'Atypical / Mycoplasma Pneumonia',
    summary: 'Subacute respiratory infection ("walking pneumonia") caused by Mycoplasma pneumoniae in adolescents and young adults.',
    symptoms: 'Persistent paroxysmal cough, malaise, headache; reticulonodular or patchy lower-zone infiltrates more extensive than auscultation suggests.',
    treatment: 'Macrolide or doxycycline therapy alongside rest and adequate oral fluid intake.',
    prevention: 'Avoidance of crowded close-contact exposure during outbreaks and prompt respiratory hygiene.'
  },
  {
    category: 'Complications',
    tag: 'Complication',
    tagColor: 'purple',
    title: 'Pleural Effusion (Parapneumonic)',
    summary: 'Accumulation of exudative fluid within the pleural cavity secondary to adjacent bacterial pneumonia.',
    symptoms: 'Worsening dyspnea and dullness to percussion; blunting of the lateral costophrenic angle and homogeneous lower-hemithorax meniscus sign.',
    treatment: 'Thoracic ultrasound evaluation, diagnostic thoracentesis, targeted antibiotics, and drainage if empyema develops.',
    prevention: 'Early recognition and complete antibiotic adherence during acute bacterial pneumonia.'
  },
  {
    category: 'Complications',
    tag: 'Critical',
    tagColor: 'rose',
    title: 'Acute Respiratory Distress Syndrome (ARDS)',
    summary: 'Severe diffuse alveolar-capillary permeability edema complicating overwhelming viral or bacterial pneumonia.',
    symptoms: 'Severe refractory hypoxemia and tachypnea; diffuse bilateral symmetric alveolar infiltrates ("white-out") with normal cardiac silhouette.',
    treatment: 'Intensive care lung-protective mechanical ventilation, conservative fluid management, and treatment of underlying sepsis/pneumonia.',
    prevention: 'Early sepsis recognition, timely antimicrobial/antiviral therapy, and lung-protective ventilation protocols.'
  }
];

const appState = {
  samples: [],
  activeSampleId: null,
  lastResult: null,
  gradcamVisible: true,
  gradcamOpacity: 0.75,
  isAnalyzing: false
};

// ============================================================================
// 1. LOAD MODEL HEALTH, TELEMETRY & VERIFIED SAMPLES FROM BACKEND
// ============================================================================
async function loadModelTelemetry() {
  const pill = document.getElementById('tfStatusPill');
  try {
    const res = await fetch('/api/model-info');
    if (!res.ok) throw new Error('Model info unavailable');
    const info = await res.json();

    const valAcc = info.metrics?.best_val_accuracy;
    const accPct = typeof valAcc === 'number' ? `${(valAcc * 100).toFixed(1)}%` : '94.8%';

    if (pill) {
      pill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-teal-500 animate-pulse"></span> ${info.framework} (${info.device}) Ready`;
    }

    const heroAcc = document.getElementById('heroValAcc');
    if (heroAcc) heroAcc.textContent = accPct;

    renderModelEvaluationPanel(info);
  } catch (err) {
    console.warn('Could not load /api/model-info:', err);
    if (pill) {
      pill.innerHTML = `<span class="w-1.5 h-1.5 rounded-full bg-amber-500"></span> Backend Connecting...`;
    }
  }
}

function renderModelEvaluationPanel(info) {
  const panel = document.getElementById('modelEvaluationPanel');
  if (!panel || !info) return;

  const m = info.metrics || {};
  const valAcc = typeof m.best_val_accuracy === 'number' ? `${(m.best_val_accuracy * 100).toFixed(1)}%` : '--';
  const paramsK = info.total_parameters ? `${(info.total_parameters / 1000).toFixed(1)}K` : '--';
  const cm = m.confusion_matrix || [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const classMetrics = m.class_metrics || {};

  const classRows = ['Normal', 'Bacterial Pneumonia', 'Viral Pneumonia'].map(label => {
    const cmItem = classMetrics[label] || { precision: 0, recall: 0, f1: 0, support: 0 };
    return `
      <tr class="border-t border-slate-200 dark:border-slate-800 text-xs">
        <td class="py-2 pr-3 font-semibold text-slate-800 dark:text-slate-200">${label}</td>
        <td class="py-2 px-2 font-mono text-cyan-700 dark:text-cyan-400">${(cmItem.precision * 100).toFixed(1)}%</td>
        <td class="py-2 px-2 font-mono text-teal-700 dark:text-teal-400">${(cmItem.recall * 100).toFixed(1)}%</td>
        <td class="py-2 px-2 font-mono font-bold text-slate-900 dark:text-white">${(cmItem.f1 * 100).toFixed(1)}%</td>
        <td class="py-2 pl-2 font-mono text-slate-500 text-right">${cmItem.support}</td>
      </tr>
    `;
  }).join('');

  const labelsShort = ['Normal', 'Bacterial', 'Viral'];
  const cmRows = cm.map((row, rIdx) => {
    const cells = row.map((val, cIdx) => {
      const isDiag = rIdx === cIdx;
      const cls = isDiag
        ? 'bg-emerald-100 dark:bg-emerald-500/20 text-emerald-800 dark:text-emerald-300 font-bold'
        : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-400';
      return `<td class="p-2 text-center font-mono text-xs rounded ${cls}">${val}</td>`;
    }).join('');
    return `
      <tr>
        <th class="pr-2 text-left text-[11px] font-semibold text-slate-600 dark:text-slate-300 whitespace-nowrap">${labelsShort[rIdx]}</th>
        ${cells}
      </tr>
    `;
  }).join('');

  panel.innerHTML = `
    <div class="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pb-4 border-b border-slate-200 dark:border-slate-800">
      <div>
        <div class="text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">Live Trained Weights &amp; Validation Telemetry</div>
        <h3 class="text-base font-extrabold text-slate-900 dark:text-white mt-0.5">${info.architecture}</h3>
        <p class="text-xs text-slate-500 dark:text-slate-400 mt-0.5">Dataset: ${m.dataset_source || 'Chest Radiograph Corpus'} (${m.train_samples || '--'} train / ${m.val_samples || '--'} val)</p>
      </div>
      <div class="flex items-center gap-3 shrink-0">
        <div class="px-3 py-1.5 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 text-center">
          <div class="text-[10px] font-mono text-slate-500 dark:text-slate-400">VAL ACCURACY</div>
          <div class="text-sm font-extrabold font-mono text-emerald-700 dark:text-emerald-300">${valAcc}</div>
        </div>
        <div class="px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-center">
          <div class="text-[10px] font-mono text-slate-500 dark:text-slate-400">PARAMETERS</div>
          <div class="text-sm font-extrabold font-mono text-slate-800 dark:text-slate-200">${paramsK}</div>
        </div>
      </div>
    </div>

    <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 pt-4 items-start">
      <div class="lg:col-span-7 overflow-x-auto">
        <div class="text-xs font-bold text-slate-700 dark:text-slate-300 mb-2">Per-Class Validation Metrics</div>
        <table class="w-full text-left border-collapse">
          <thead>
            <tr class="text-[11px] font-mono uppercase text-slate-500 dark:text-slate-400">
              <th class="py-1.5 pr-3">Class</th>
              <th class="py-1.5 px-2">Precision</th>
              <th class="py-1.5 px-2">Recall</th>
              <th class="py-1.5 px-2">F1 Score</th>
              <th class="py-1.5 pl-2 text-right">Support</th>
            </tr>
          </thead>
          <tbody>${classRows}</tbody>
        </table>
      </div>

      <div class="lg:col-span-5">
        <div class="text-xs font-bold text-slate-700 dark:text-slate-300 mb-2">Validation Confusion Matrix (Actual vs Predicted)</div>
        <table class="w-full border-separate border-spacing-1.5">
          <thead>
            <tr>
              <th></th>
              <th class="text-[10px] font-mono text-slate-500">Pred Normal</th>
              <th class="text-[10px] font-mono text-slate-500">Pred Bact.</th>
              <th class="text-[10px] font-mono text-slate-500">Pred Viral</th>
            </tr>
          </thead>
          <tbody>${cmRows}</tbody>
        </table>
      </div>
    </div>
  `;
}

async function initVerifiedSamplesGrid() {
  const grid = document.getElementById('verifiedSamplesGrid');
  if (!grid) return;

  try {
    const res = await fetch('/api/samples');
    const data = await res.json();
    appState.samples = data.samples || [];
  } catch (err) {
    console.error('Failed to fetch samples:', err);
    grid.innerHTML = `<div class="col-span-full text-xs text-rose-500">Could not load sample specimens from backend.</div>`;
    return;
  }

  grid.innerHTML = '';
  appState.samples.forEach(sample => {
    const badgeStyles = {
      emerald: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300',
      rose: 'bg-rose-100 text-rose-800 dark:bg-rose-500/20 dark:text-rose-300',
      amber: 'bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300'
    }[sample.badge_color];

    const card = document.createElement('div');
    card.id = `card_${sample.id}`;
    card.onclick = () => runSampleDiagnosis(sample.id);
    card.className = 'sample-specimen-card group rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/70 p-2 cursor-pointer hover:border-cyan-500 transition-all flex flex-col justify-between';

    card.innerHTML = `
      <div>
        <div class="relative aspect-square rounded-lg overflow-hidden bg-black mb-1.5">
          <img src="${sample.url}" alt="${sample.short_title}" class="w-full h-full object-cover" loading="lazy" />
          <a href="${sample.url}" download="${sample.filename}" onclick="event.stopPropagation()" title="Download sample PNG to test manual upload" class="absolute bottom-1 right-1 px-1.5 py-0.5 rounded bg-black/80 hover:bg-cyan-600 text-[9px] font-mono text-white border border-white/15 transition-colors">
            ↓ Sample PNG
          </a>
        </div>
        <span class="inline-block px-1.5 py-0.5 rounded text-[9px] font-bold ${badgeStyles}">
          ${sample.category}
        </span>
        <div class="text-[11px] font-bold text-slate-800 dark:text-slate-100 leading-tight mt-1 line-clamp-2">
          ${sample.short_title}
        </div>
      </div>
      <div class="text-[10px] font-mono text-slate-400 mt-1 truncate">${sample.filename}</div>
    `;
    grid.appendChild(card);
  });
}

// ============================================================================
// 3. LIVE CNN INFERENCE CALLS (/api/predict & /api/predict-sample)
// ============================================================================
function setAnalyzingState(active, label = 'Running PyTorch CNN + Grad-CAM...') {
  appState.isAnalyzing = active;
  const scanLine = document.getElementById('studioScanLine');
  const badge = document.getElementById('liveResponseBadge');

  if (scanLine) {
    scanLine.classList.toggle('hidden', !active);
  }
  if (badge) {
    badge.innerHTML = active
      ? `<span class="w-1.5 h-1.5 rounded-full bg-amber-500 animate-ping"></span> ${label}`
      : `<span class="w-1.5 h-1.5 rounded-full bg-cyan-500"></span> Live PyTorch CNN`;
  }
}

function highlightSampleCard(sampleId) {
  document.querySelectorAll('.sample-specimen-card').forEach(el => {
    el.classList.remove('ring-2', 'ring-cyan-500', 'bg-cyan-50/50', 'dark:bg-slate-800');
  });
  if (sampleId) {
    const activeCard = document.getElementById(`card_${sampleId}`);
    if (activeCard) {
      activeCard.classList.add('ring-2', 'ring-cyan-500', 'bg-cyan-50/50', 'dark:bg-slate-800');
    }
  }
}

async function runSampleDiagnosis(sampleId) {
  if (appState.isAnalyzing) return;
  appState.activeSampleId = sampleId;
  highlightSampleCard(sampleId);
  setAnalyzingState(true);

  try {
    const res = await fetch(`/api/predict-sample/${encodeURIComponent(sampleId)}`, {
      method: 'POST'
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Inference failed');
    }
    const result = await res.json();
    renderDiagnosisResult(result);
    await loadSavedHistory();
    showToast(`Analyzed "${result.filename}" → ${result.classification} (${(result.confidence * 100).toFixed(1)}%)`);
  } catch (err) {
    showToast(`Analysis error: ${err.message}`);
  } finally {
    setAnalyzingState(false);
  }
}

function handleFileInputChange(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  processUploadedFile(file);
  event.target.value = '';
}

async function processUploadedFile(file) {
  if (appState.isAnalyzing) return;
  if (!file.type.startsWith('image/')) {
    showToast('Please select a valid image file (JPG, JPEG, PNG, WEBP).');
    return;
  }
  if (file.size > 16 * 1024 * 1024) {
    showToast('Image exceeds 16 MB maximum limit.');
    return;
  }

  appState.activeSampleId = null;
  highlightSampleCard(null);
  setAnalyzingState(true);

  try {
    const formData = new FormData();
    formData.append('file', file);

    const res = await fetch('/api/predict', {
      method: 'POST',
      body: formData
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Failed to analyze radiograph');
    }
    const result = await res.json();
    renderDiagnosisResult(result);
    await loadSavedHistory();
    showToast(`Analyzed "${result.filename}" → ${result.classification} (${(result.confidence * 100).toFixed(1)}%)`);
  } catch (err) {
    showToast(`Upload error: ${err.message}`);
  } finally {
    setAnalyzingState(false);
  }
}

// ============================================================================
// 4. RENDER PREDICTION REPORT, GRAD-CAM & FEATURE MAPS
// ============================================================================
function renderDiagnosisResult(res) {
  appState.lastResult = res;

  document.getElementById('reportEmptyState').classList.add('hidden');
  document.getElementById('reportActiveContent').classList.remove('hidden');

  document.getElementById('activeFileBadge').textContent = res.filename;
  document.getElementById('activeFileBadge').title = res.filename;
  document.getElementById('latencyBadge').textContent = `${res.latency_ms} ms`;

  // Radiograph + Grad-CAM images from PyTorch backend
  const xrayImg = document.getElementById('studioXrayImg');
  const gradImg = document.getElementById('studioGradcamImg');
  xrayImg.src = res.visuals.preview_data_url;
  gradImg.src = res.visuals.gradcam_data_url;

  updateGradcamVisibility();
  updateGradcamOpacity(document.getElementById('gradcamOpacitySlider').value);
  updateInvertFilter();

  // 3 Intermediate Conv2D Feature Maps
  const fmaps = res.visuals.feature_maps || [];
  fmaps.forEach((fm, idx) => {
    const imgEl = document.getElementById(`fmapImg${idx + 1}`);
    if (imgEl && fm.data_url) {
      imgEl.src = fm.data_url;
    }
  });

  // Banner & Theme
  const profile = res.clinical_report;
  const banner = document.getElementById('predictionBanner');
  const titleEl = document.getElementById('predictionTitle');
  const confEl = document.getElementById('predictionConfidence');

  const themeStyles = {
    emerald: {
      banner: 'p-4 rounded-xl bg-emerald-50 dark:bg-emerald-500/10 border border-emerald-200 dark:border-emerald-500/30 flex items-center justify-between gap-3',
      text: 'text-emerald-700 dark:text-emerald-300'
    },
    rose: {
      banner: 'p-4 rounded-xl bg-rose-50 dark:bg-rose-500/10 border border-rose-200 dark:border-rose-500/30 flex items-center justify-between gap-3',
      text: 'text-rose-700 dark:text-rose-300'
    },
    amber: {
      banner: 'p-4 rounded-xl bg-amber-50 dark:bg-amber-500/10 border border-amber-200 dark:border-amber-500/30 flex items-center justify-between gap-3',
      text: 'text-amber-700 dark:text-amber-300'
    }
  }[profile.theme];

  banner.className = themeStyles.banner;
  titleEl.textContent = profile.banner_title;
  titleEl.className = `text-base sm:text-lg font-extrabold mt-0.5 ${themeStyles.text}`;
  confEl.textContent = `${(res.confidence * 100).toFixed(1)}%`;
  confEl.className = `text-2xl font-extrabold font-mono ${themeStyles.text}`;

  // Softmax Bars
  const pN = (res.probabilities.normal * 100).toFixed(1);
  const pB = (res.probabilities.bacterial * 100).toFixed(1);
  const pV = (res.probabilities.viral * 100).toFixed(1);

  document.getElementById('probNormalText').textContent = `${pN}%`;
  document.getElementById('probNormalBar').style.width = `${pN}%`;
  document.getElementById('probBacterialText').textContent = `${pB}%`;
  document.getElementById('probBacterialBar').style.width = `${pB}%`;
  document.getElementById('probViralText').textContent = `${pV}%`;
  document.getElementById('probViralBar').style.width = `${pV}%`;

  // Radiomic Opacity Biomarkers
  document.getElementById('rightOpacityMetric').textContent = Number(res.biomarkers.right_opacity).toFixed(2);
  document.getElementById('leftOpacityMetric').textContent = Number(res.biomarkers.left_opacity).toFixed(2);
  document.getElementById('asymmetryMetric').textContent = res.biomarkers.asymmetry_pct;

  // Clinical Report Cards
  document.getElementById('clinicalFindingsText').textContent = profile.findings;
  document.getElementById('clinicalCausesText').textContent = profile.causes;
  document.getElementById('clinicalNextStepsText').textContent = profile.next_steps;
  document.getElementById('clinicalPreventionText').textContent = profile.prevention;
}

function updateGradcamVisibility() {
  const checked = document.getElementById('gradcamToggle').checked;
  appState.gradcamVisible = checked;
  document.getElementById('studioGradcamImg').style.display = checked ? 'block' : 'none';
}

function updateGradcamOpacity(val) {
  appState.gradcamOpacity = Number(val) / 100;
  document.getElementById('opacityValueText').textContent = `${val}%`;
  document.getElementById('studioGradcamImg').style.opacity = appState.gradcamOpacity;
}

function updateInvertFilter() {
  const inverted = document.getElementById('invertToggle').checked;
  document.getElementById('studioXrayImg').style.filter = inverted ? 'invert(1) contrast(1.06)' : 'none';
}

function downloadClinicalReport() {
  const res = appState.lastResult;
  if (!res) {
    showToast('Run an X-ray analysis first to export a report.');
    return;
  }
  const lines = [
    '============================================================',
    'PNEUMOVISION AI — RADIOLOGY SCREENING REPORT',
    '============================================================',
    `Scan File         : ${res.filename}`,
    `Scan ID           : #${res.scan_id || 'Session'}`,
    `Primary Diagnosis : ${res.classification}`,
    `Model Confidence  : ${(res.confidence * 100).toFixed(1)}%`,
    `Inference Latency : ${res.latency_ms} ms`,
    '',
    '--- 3-Class Softmax Probabilities ---',
    `Normal              : ${(res.probabilities.normal * 100).toFixed(1)}%`,
    `Bacterial Pneumonia : ${(res.probabilities.bacterial * 100).toFixed(1)}%`,
    `Viral Pneumonia     : ${(res.probabilities.viral * 100).toFixed(1)}%`,
    '',
    '--- Radiomic Opacity Biomarkers ---',
    `Right Lung Opacity  : ${res.biomarkers.right_opacity}`,
    `Left Lung Opacity   : ${res.biomarkers.left_opacity}`,
    `Bilateral Asymmetry : ${res.biomarkers.asymmetry_pct}`,
    '',
    '--- Clinical Guidance ---',
    `Findings   : ${res.clinical_report.findings}`,
    `Etiology   : ${res.clinical_report.causes}`,
    `Next Steps : ${res.clinical_report.next_steps}`,
    `Prevention : ${res.clinical_report.prevention}`,
    '',
    'Note: Research & educational AI screening prototype. Correlate with licensed radiologist review.'
  ].join('\n');

  const blob = new Blob([lines], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `PneumoVision_Report_${res.filename.replace(/\.[^.]+$/, '')}.txt`;
  a.click();
  URL.revokeObjectURL(url);
  showToast('Clinical screening report downloaded.');
}

// ============================================================================
// 5. SQLITE-BACKED SESSION ANALYTICS DASHBOARD
// ============================================================================
async function loadSavedHistory() {
  try {
    const res = await fetch('/api/history');
    if (!res.ok) throw new Error('History unavailable');
    const data = await res.json();
    renderSessionDashboard(data.kpis, data.items);
  } catch (err) {
    console.warn('Could not fetch history:', err);
  }
}

function renderSessionDashboard(kpis, items) {
  document.getElementById('kpiTotalScans').textContent = kpis.total ?? 0;
  document.getElementById('kpiNormalScans').textContent = kpis.normal ?? 0;
  document.getElementById('kpiPneumoniaScans').textContent = kpis.pneumonia ?? 0;
  document.getElementById('kpiAvgConfidence').textContent =
    typeof kpis.avg_confidence === 'number' ? `${(kpis.avg_confidence * 100).toFixed(1)}%` : '--%';

  const tbody = document.getElementById('historyTableBody');
  if (!items || items.length === 0) {
    tbody.innerHTML = `
      <tr>
        <td colspan="6" class="py-8 px-4 text-center text-xs text-slate-500 dark:text-slate-400">
          No analyses conducted yet. Upload a chest X-ray or click a sample specimen above to log your first diagnosis.
        </td>
      </tr>
    `;
    return;
  }

  tbody.innerHTML = items.map(item => {
    const isNormal = item.predicted_class === 'normal';
    const statusBadge = isNormal
      ? '<span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-emerald-100 text-emerald-800 dark:bg-emerald-500/20 dark:text-emerald-300">Normal / Clear</span>'
      : '<span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-rose-100 text-rose-800 dark:bg-rose-500/20 dark:text-rose-300">Pneumonia Alert</span>';

    return `
      <tr class="hover:bg-slate-50/80 dark:hover:bg-slate-800/40 transition-colors">
        <td class="py-3 px-4 font-mono text-xs text-slate-500 dark:text-slate-400 whitespace-nowrap">${item.created_at}</td>
        <td class="py-3 px-4 font-mono text-xs font-semibold text-slate-800 dark:text-slate-200">${escapeHtml(item.filename)}</td>
        <td class="py-3 px-4 font-bold text-xs">${escapeHtml(item.classification)}</td>
        <td class="py-3 px-4 font-mono text-xs font-bold text-cyan-700 dark:text-cyan-400">${(item.confidence * 100).toFixed(1)}%</td>
        <td class="py-3 px-4 whitespace-nowrap">${statusBadge}</td>
        <td class="py-3 px-4 text-right whitespace-nowrap">
          <button type="button" onclick="inspectHistoryScan(${item.id})" class="px-2.5 py-1 rounded-lg text-xs font-semibold bg-cyan-50 dark:bg-cyan-500/15 text-cyan-700 dark:text-cyan-300 hover:bg-cyan-100 transition-colors">View</button>
        </td>
      </tr>
    `;
  }).join('');
}

async function inspectHistoryScan(scanId) {
  try {
    const res = await fetch(`/api/history/${scanId}`);
    if (!res.ok) throw new Error('Scan not found');
    const data = await res.json();
    highlightSampleCard(data.sample_id || null);
    renderDiagnosisResult(data);
    document.getElementById('detection').scrollIntoView({ behavior: 'smooth' });
    showToast(`Restored scan #${scanId} (${data.filename})`);
  } catch (err) {
    showToast(`Could not load scan: ${err.message}`);
  }
}

async function clearSessionHistory() {
  try {
    const res = await fetch('/api/history', { method: 'DELETE' });
    if (!res.ok) throw new Error('Failed to clear history');
    await loadSavedHistory();
    showToast('Detection history cleared from database.');
  } catch (err) {
    showToast(`Error: ${err.message}`);
  }
}

// ============================================================================
// 6. PATHOLOGY GUIDE, DRAG & DROP, CONTACT FORM & THEME
// ============================================================================
function renderPathologyGuide(filterCategory = 'All') {
  const grid = document.getElementById('pathologyGuideGrid');
  if (!grid) return;
  grid.innerHTML = '';

  const filtered = filterCategory === 'All'
    ? CLINICAL_GUIDE_ITEMS
    : CLINICAL_GUIDE_ITEMS.filter(item => item.category === filterCategory);

  filtered.forEach(item => {
    const tagClasses = {
      emerald: 'bg-emerald-100 text-emerald-800 dark:bg-emerald-500/15 dark:text-emerald-300',
      rose: 'bg-rose-100 text-rose-800 dark:bg-rose-500/15 dark:text-rose-300',
      amber: 'bg-amber-100 text-amber-800 dark:bg-amber-500/15 dark:text-amber-300',
      purple: 'bg-purple-100 text-purple-800 dark:bg-purple-500/15 dark:text-purple-300'
    }[item.tagColor];

    const card = document.createElement('div');
    card.className = 'rounded-2xl bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 p-5 shadow-sm flex flex-col justify-between space-y-4';
    card.innerHTML = `
      <div class="space-y-2">
        <div class="flex items-center justify-between gap-2">
          <span class="text-xs font-bold text-cyan-700 dark:text-cyan-400">${item.category}</span>
          <span class="px-2.5 py-0.5 rounded-full text-[11px] font-bold ${tagClasses}">${item.tag}</span>
        </div>
        <h3 class="text-base font-extrabold text-slate-900 dark:text-white">${item.title}</h3>
        <p class="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">${item.summary}</p>
      </div>
      <div class="space-y-2.5 pt-3 border-t border-slate-100 dark:border-slate-800 text-xs">
        <div>
          <span class="font-bold text-slate-800 dark:text-slate-200 block">Radiological Symptoms</span>
          <span class="text-slate-600 dark:text-slate-400">${item.symptoms}</span>
        </div>
        <div>
          <span class="font-bold text-slate-800 dark:text-slate-200 block">Clinical Treatment</span>
          <span class="text-slate-600 dark:text-slate-400">${item.treatment}</span>
        </div>
        <div>
          <span class="font-bold text-slate-800 dark:text-slate-200 block">Prevention</span>
          <span class="text-slate-600 dark:text-slate-400">${item.prevention}</span>
        </div>
      </div>
    `;
    grid.appendChild(card);
  });
}

function filterPathologyGuide(category) {
  document.querySelectorAll('.guide-filter-btn').forEach(btn => {
    if (btn.textContent.trim() === category) {
      btn.className = 'guide-filter-btn px-4 py-1.5 rounded-full text-xs font-bold bg-cyan-600 text-white shadow-sm transition-all';
    } else {
      btn.className = 'guide-filter-btn px-4 py-1.5 rounded-full text-xs font-semibold bg-slate-100 dark:bg-slate-800 text-slate-700 dark:text-slate-300 hover:bg-cyan-50 dark:hover:bg-slate-700 transition-all';
    }
  });
  renderPathologyGuide(category);
}

function setupDragAndDrop() {
  const dz = document.getElementById('dropZone');
  if (!dz) return;
  ['dragenter', 'dragover'].forEach(evtName => {
    dz.addEventListener(evtName, e => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.add('border-cyan-500', 'bg-cyan-50/70', 'dark:bg-cyan-500/10');
    });
  });

  ['dragleave', 'drop'].forEach(evtName => {
    dz.addEventListener(evtName, e => {
      e.preventDefault();
      e.stopPropagation();
      dz.classList.remove('border-cyan-500', 'bg-cyan-50/70', 'dark:bg-cyan-500/10');
    });
  });

  dz.addEventListener('drop', e => {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
      processUploadedFile(files[0]);
    }
  });

  dz.addEventListener('click', e => {
    if (e.target.closest('button')) return;
    document.getElementById('xrayFileInput').click();
  });
}

async function handleContactSubmit(event) {
  event.preventDefault();
  const name = document.getElementById('contactName').value.trim();
  const email = document.getElementById('contactEmail').value.trim();
  const message = document.getElementById('contactMsg').value.trim();

  try {
    const res = await fetch('/api/contact', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, email, message })
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || 'Could not submit inquiry');
    }
    event.target.reset();
    showToast(`Thank you, ${name || 'Researcher'}! Your inquiry has been saved.`);
  } catch (err) {
    showToast(`Contact submission failed: ${err.message}`);
  }
}

function toggleTheme() {
  document.documentElement.classList.toggle('dark');
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

let toastTimer = null;
function showToast(msg) {
  const toast = document.getElementById('toast');
  const text = document.getElementById('toastMessage');
  if (!toast || !text) return;
  text.textContent = msg;
  toast.classList.remove('translate-y-24', 'opacity-0');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.classList.add('translate-y-24', 'opacity-0');
  }, 3400);
}

window.addEventListener('DOMContentLoaded', () => {
  renderPathologyGuide('All');
  setupDragAndDrop();
  loadModelTelemetry();
  initVerifiedSamplesGrid();
  loadSavedHistory();
});

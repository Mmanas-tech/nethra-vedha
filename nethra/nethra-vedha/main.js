/* ============================================================
   NETHRA-VEDHA — Main Application Logic
   Backend Integration with Telugu Manuscript OCR API
   ============================================================ */

// ===== BACKEND CONFIG =====
// In development: Vite proxy routes /api/* to the ngrok backend (avoids CORS)
// In production: Change this to the actual backend URL
const API_TRANSCRIBE = '/api/transcribe';

// ===== MANUSCRIPT VARIANTS =====
const VARIANTS = [
  {
    name: 'Devanagari',
    type: 'Manuscripts',
    desc: 'Experience heritage translation through intelligent OCR workflows inspired by archival labs.',
    image: '/images/manuscript-devanagari.png',
    themeClass: '',
    color: '#D4892A',
  },
  {
    name: 'Grantha Script',
    type: 'Manuscripts',
    desc: 'Decode the elegant Grantha writing system used to preserve Sanskrit and Tamil literary traditions.',
    image: '/images/manuscript-grantha.png',
    themeClass: 'variant-ochre',
    color: '#C68A2E',
  },
  {
    name: 'Palm Leaf',
    type: 'Manuscripts',
    desc: 'Transcribe ancient palm-leaf manuscripts — the most enduring medium of South Asian textual heritage.',
    image: '/images/manuscript-palmleaf.png',
    themeClass: 'variant-brown',
    color: '#8B6634',
  },
];

// ===== MOCK TRANSCRIPTION FALLBACKS =====
const MOCK_TRANSCRIPTIONS = {
  sanskrit: `॥ श्रीमद्भगवद्गीता ॥

धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ।
मामकाः पाण्डवाश्चैव किमकुर्वत सञ्जय ॥ १ ॥

श्रीभगवानुवाच —
अशोच्यानन्वशोचस्त्वं प्रज्ञावादांश्च भाषसे ।
गतासूनगतासूंश्च नानुशोचन्ति पण्डिताः ॥ ११ ॥

न त्वेवाहं जातु नासं न त्वं नेमे जनाधिपाः ।
न चैव न भविष्यामः सर्वे वयमतः परम् ॥ १२ ॥

देहिनोऽस्मिन्यथा देहे कौमारं यौवनं जरा ।
तथा देहान्तरप्राप्तिर्धीरस्तत्र न मुह्यति ॥ १३ ॥`,
  english: `|| Srimad Bhagavad Gita ||

On the sacred field of Kurukshetra, assembled and eager for battle,
what did my sons and the sons of Pandu do, O Sanjaya? || 1 ||

The Blessed Lord said:
You grieve for those who should not be grieved for,
yet you speak words of wisdom.
The wise grieve neither for the living nor for the dead. || 11 ||

There was never a time when I did not exist,
nor you, nor any of these kings of men.
Nor will there ever be a time when we shall cease to be. || 12 ||

Just as the embodied soul passes through childhood,
youth, and old age in this body,
so too does it pass into another body.
The steadfast one is not troubled by this. || 13 ||`,
  hindi: `॥ श्रीमद्भगवद्गीता ॥

धर्मभूमि कुरुक्षेत्र में एकत्रित, युद्ध के लिए तत्पर,
मेरे पुत्रों और पांडुपुत्रों ने क्या किया, हे संजय? ॥ १ ॥

श्रीभगवान बोले —
तुम उनके लिए शोक करते हो जिनके लिए शोक नहीं करना चाहिए,
फिर भी ज्ञान की बातें करते हो।
बुद्धिमान लोग न जीवित के लिए शोक करते हैं, न मृत के लिए। ॥ ११ ॥

ऐसा कोई समय नहीं था जब मैं नहीं था,
न तुम, न ये सभी राजा।
और न ही कभी ऐसा समय आएगा जब हम नहीं रहेंगे। ॥ १२ ॥`,
  tamil: `॥ ஸ்ரீமத் பகவத் கீதை ॥

தர்மபூமியான குருக்ஷேத்திரத்தில் ஒன்று கூடி, போருக்குத் தயாராகி,
என் புதல்வர்களும் பாண்டவர்களும் என்ன செய்தார்கள், சஞ்சயா? ॥ 1 ॥

பகவான் கூறினார் —
எவர்களுக்காக வருந்தக்கூடாதோ அவர்களுக்காக நீ வருந்துகிறாய்,
ஆயினும் அறிவுரைகள் பேசுகிறாய்.
அறிவாளிகள் உயிருள்ளவர்களுக்காகவோ இறந்தவர்களுக்காகவோ
வருந்துவதில்லை. ॥ 11 ॥`,
};

// ===== STATE =====
let currentVariant = 0;
let currentPage = 'landing';
let uploadedImage = null;
let uploadedFile = null; // The actual File object for API upload
let zoomLevel = 1;
let apiResponse = null; // Store the backend response
let processingStartTime = 0;
let currentTranscriptionLanguage = 'telugu';
let variantCycleTimer = null;

// ===== DOM ELEMENTS =====
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

// ===== INITIALIZATION =====
document.addEventListener('DOMContentLoaded', () => {
  initLoading();
  initNavbar();
  initVariants();
  initParallax();
  initScrollReveal();
  initFAQ();
  initUpload();
  initResults();
  createAmbientParticles();
});

// ===== LOADING SCREEN =====
function initLoading() {
  const overlay = $('#loading-overlay');
  const bar = $('#loading-bar');
  const percent = $('#loading-percent');

  let progress = 0;
  const interval = setInterval(() => {
    progress += Math.random() * 15 + 2;
    if (progress > 100) progress = 100;

    bar.style.width = progress + '%';
    percent.textContent = `Loading ${Math.round(progress)}%`;

    if (progress >= 100) {
      clearInterval(interval);
      setTimeout(() => {
        overlay.classList.add('hide');
        setTimeout(() => {
          document.body.classList.add('loaded');
        }, 400);
      }, 400);
    }
  }, 120);
}

// ===== NAVBAR =====
function initNavbar() {
  const navbar = $('#navbar');
  const hamburger = $('#nav-hamburger');
  const navLinks = $('#nav-links');

  window.addEventListener('scroll', () => {
    if (window.scrollY > 50) {
      navbar.classList.add('scrolled');
    } else {
      navbar.classList.remove('scrolled');
    }
  });

  hamburger.addEventListener('click', () => {
    hamburger.classList.toggle('open');
    navLinks.classList.toggle('open');
  });

  $$('.nav-link').forEach((link) => {
    link.addEventListener('click', (e) => {
      e.preventDefault();
      const target = document.querySelector(link.getAttribute('href'));
      if (target) {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
      hamburger.classList.remove('open');
      navLinks.classList.remove('open');
    });
  });
}

// ===== MANUSCRIPT VARIANTS =====
function initVariants() {
  $$('.variant-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const idx = parseInt(btn.dataset.variant, 10);
      switchVariant(idx);
      restartVariantCycle();
    });
  });

  startVariantCycle();

  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      stopVariantCycle();
    } else {
      startVariantCycle();
    }
  });
}

function startVariantCycle() {
  stopVariantCycle();
  variantCycleTimer = setInterval(() => {
    if (currentPage !== 'landing') return;
    const next = (currentVariant + 1) % VARIANTS.length;
    switchVariant(next);
  }, 5000);
}

function stopVariantCycle() {
  if (variantCycleTimer) {
    clearInterval(variantCycleTimer);
    variantCycleTimer = null;
  }
}

function restartVariantCycle() {
  startVariantCycle();
}

function switchVariant(idx) {
  if (idx === currentVariant) return;
  currentVariant = idx;
  const variant = VARIANTS[idx];

  $$('.variant-btn').forEach((b, i) => {
    b.classList.toggle('active', i === idx);
  });

  $$('.hero-bg-image').forEach((bg, i) => {
    bg.classList.toggle('active', i === idx);
  });

  const nameEl = $('.variant-name');
  const typeEl = $('.variant-type');
  const descEl = $('#hero-desc');

  nameEl.style.opacity = '0';
  typeEl.style.opacity = '0';
  descEl.style.opacity = '0';

  setTimeout(() => {
    nameEl.textContent = variant.name;
    typeEl.textContent = variant.type;
    descEl.textContent = variant.desc;
    nameEl.style.opacity = '1';
    typeEl.style.opacity = '1';
    descEl.style.opacity = '1';
  }, 300);

  document.body.className = '';
  if (variant.themeClass) {
    document.body.classList.add(variant.themeClass);
  }
  if (document.body.classList.contains('loaded')) {
    document.body.classList.add('loaded');
  }
}

// ===== PARALLAX SCROLL =====
function initParallax() {
  const heroBgs = $$('.hero-bg-image');

  window.addEventListener('scroll', () => {
    const scrollY = window.scrollY;
    const heroHeight = window.innerHeight;

    if (scrollY < heroHeight * 1.5) {
      const parallaxOffset = scrollY * 0.3;
      heroBgs.forEach((bg) => {
        bg.style.transform = `translateY(${parallaxOffset}px) scale(1.1)`;
      });

      const opacity = Math.max(0, 1 - scrollY / (heroHeight * 0.6));
      const heroContent = $('.hero-content');
      if (heroContent) {
        heroContent.style.opacity = opacity;
        heroContent.style.transform = `translateY(${scrollY * 0.2}px)`;
      }
    }
  });
}

// ===== SCROLL REVEAL =====
function initScrollReveal() {
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('revealed');
        }
      });
    },
    {
      threshold: 0.1,
      rootMargin: '0px 0px -50px 0px',
    }
  );

  $$('.reveal-card').forEach((el, i) => {
    el.style.transitionDelay = `${i * 0.1}s`;
    observer.observe(el);
  });
}

// ===== FAQ =====
function initFAQ() {
  $$('.faq-question').forEach((q) => {
    q.addEventListener('click', () => {
      const item = q.closest('.faq-item');
      const isOpen = item.classList.contains('open');

      $$('.faq-item').forEach((i) => i.classList.remove('open'));

      if (!isOpen) {
        item.classList.add('open');
      }
    });
  });
}

// ===== FILE UPLOAD =====
function initUpload() {
  const fileInput = $('#file-input');

  const uploadButtons = ['#btn-upload', '#cta-upload-btn'];
  uploadButtons.forEach((sel) => {
    const btn = $(sel);
    if (btn) {
      btn.addEventListener('click', () => fileInput.click());
    }
  });

  // Start Demo buttons -> fetch default manuscript as blob, then send to API
  const demoButtons = ['#btn-start-demo', '#cta-demo-btn'];
  demoButtons.forEach((sel) => {
    const btn = $(sel);
    if (btn) {
      btn.addEventListener('click', async () => {
        uploadedImage = VARIANTS[currentVariant].image;
        // Fetch the demo image as a File for API upload
        try {
          const response = await fetch(VARIANTS[currentVariant].image);
          const blob = await response.blob();
          uploadedFile = new File([blob], 'demo_manuscript.png', { type: blob.type });
        } catch {
          uploadedFile = null;
        }
        startProcessing('demo_manuscript.png');
      });
    }
  });

  // File input change
  fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
      uploadedFile = file; // Store the actual File for API
      const reader = new FileReader();
      reader.onload = (ev) => {
        uploadedImage = ev.target.result;
        startProcessing(file.name);
      };
      reader.readAsDataURL(file);
    }
  });
}

// ===== PAGE TRANSITIONS =====
function switchPage(from, to) {
  const fromPage = $(`#page-${from}`);
  const toPage = $(`#page-${to}`);

  fromPage.classList.add('page-transition-out');

  setTimeout(() => {
    fromPage.classList.remove('active-page', 'page-transition-out');
    toPage.classList.add('active-page', 'page-transition-in');
    window.scrollTo(0, 0);
    currentPage = to;

    setTimeout(() => {
      toPage.classList.remove('page-transition-in');
    }, 600);
  }, 500);
}

// ===== API CALL =====
async function callTranscribeAPI(file) {
  const formData = new FormData();
  formData.append('image', file);
  formData.append('mode', 'auto');
  formData.append('save_preprocessed', 'true');
  formData.append('save_json', 'true');
  formData.append('save_overlay', 'true');
  formData.append('use_cpu', 'false');
  formData.append('strict_gpu', 'false');

  const response = await fetch(API_TRANSCRIBE, {
    method: 'POST',
    body: formData,
    // No extra headers needed — Vite proxy adds ngrok-skip-browser-warning
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`API Error ${response.status}: ${errorText}`);
  }

  return await response.json();
}

// ===== PROCESSING PAGE =====
function startProcessing(filename) {
  $('#processing-filename').textContent = filename;
  switchPage('landing', 'processing');
  processingStartTime = Date.now();

  // Reset processing state
  $$('.proc-step').forEach((s) => {
    s.classList.remove('active', 'done', 'error');
    s.querySelector('.proc-step-status').textContent = 'Pending';
  });
  $('#processing-bar-fill').style.width = '0%';
  $('#processing-percent').textContent = '0%';

  const steps = $$('.proc-step');
  const totalSteps = steps.length;
  let currentStep = 0;
  let apiDone = false;
  let apiError = null;

  // Start the real API call in background
  const apiPromise = uploadedFile
    ? callTranscribeAPI(uploadedFile)
    : Promise.reject(new Error('No file to upload'));

  apiPromise
    .then((response) => {
      apiResponse = response;
      apiDone = true;
      console.log('API Response:', response);
    })
    .catch((err) => {
      console.error('API Error:', err);
      apiError = err;
      apiDone = true;
      // We'll still show results with fallback data
      apiResponse = null;
    });

  // Animate processing steps — advance through first 4 steps on a timer,
  // then wait for the API to finish before completing steps 5 & 6
  function processStep() {
    if (currentStep >= totalSteps) {
      // All steps done, navigate to results
      const elapsed = ((Date.now() - processingStartTime) / 1000).toFixed(1);
      setTimeout(() => {
        showResults(elapsed, apiError);
      }, 600);
      return;
    }

    const step = steps[currentStep];
    step.classList.add('active');
    step.querySelector('.proc-step-status').textContent = 'Processing';

    const targetProgress = ((currentStep + 1) / totalSteps) * 100;
    const startProgress = (currentStep / totalSteps) * 100;

    // For the last 2 steps, wait for the API to finish
    const isWaitingStep = currentStep >= totalSteps - 2;

    if (isWaitingStep && !apiDone) {
      // Animate progress slowly while waiting for API
      let waitProgress = startProgress;
      const slowInterval = setInterval(() => {
        waitProgress += 0.3;
        if (waitProgress > targetProgress - 5) waitProgress = targetProgress - 5;
        $('#processing-bar-fill').style.width = waitProgress + '%';
        $('#processing-percent').textContent = Math.round(waitProgress) + '%';

        if (apiDone) {
          clearInterval(slowInterval);
          // Complete this step
          finishStep(step, currentStep, targetProgress);
        }
      }, 100);
    } else {
      // Normal animated step
      const duration = 800 + Math.random() * 600;
      let startTime = null;

      function animateProgress(timestamp) {
        if (!startTime) startTime = timestamp;
        const elapsed = timestamp - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const currentProgress = startProgress + (targetProgress - startProgress) * easeOutExpo(progress);

        $('#processing-bar-fill').style.width = currentProgress + '%';
        $('#processing-percent').textContent = Math.round(currentProgress) + '%';

        if (progress < 1) {
          requestAnimationFrame(animateProgress);
        } else {
          finishStep(step, currentStep, targetProgress);
        }
      }
      requestAnimationFrame(animateProgress);
    }
  }

  function finishStep(step, stepIdx, targetProgress) {
    step.classList.remove('active');

    if (apiError && stepIdx === totalSteps - 1) {
      // Mark last step with warning but still proceed
      step.classList.add('done');
      step.querySelector('.proc-step-status').textContent = 'Fallback';
    } else {
      step.classList.add('done');
      step.querySelector('.proc-step-status').textContent = 'Complete';
    }

    $('#processing-bar-fill').style.width = targetProgress + '%';
    $('#processing-percent').textContent = Math.round(targetProgress) + '%';

    currentStep++;
    setTimeout(processStep, 250);
  }

  setTimeout(processStep, 600);
}

function easeOutExpo(t) {
  return t === 1 ? 1 : 1 - Math.pow(2, -10 * t);
}

function decodeUnicodeEscapes(text) {
  if (typeof text !== 'string' || !text.includes('\\u')) return text;
  try {
    return JSON.parse(`"${text.replace(/\\/g, '\\\\').replace(/"/g, '\\"')}"`);
  } catch {
    return text;
  }
}

function looksLikeUtf16LeMojibake(text) {
  if (typeof text !== 'string' || text.length < 6) return false;
  let controlCount = 0;
  let lowByteCount = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code <= 0x1f && code !== 0x09 && code !== 0x0a && code !== 0x0d) controlCount++;
    if (code <= 0xff) lowByteCount++;
  }
  return controlCount > Math.max(4, text.length * 0.12) && lowByteCount === text.length;
}

function decodeUtf16LeMojibake(text) {
  if (!looksLikeUtf16LeMojibake(text)) return text;
  const bytes = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) {
    bytes[i] = text.charCodeAt(i) & 0xff;
  }
  const evenBytes = bytes.length % 2 === 0 ? bytes : bytes.slice(0, bytes.length - 1);
  try {
    const decoded = new TextDecoder('utf-16le').decode(evenBytes);
    return decoded || text;
  } catch {
    return text;
  }
}

function normalizeTranscriptionText(text) {
  if (typeof text !== 'string') return text;
  const escapedDecoded = decodeUnicodeEscapes(text);
  return decodeUtf16LeMojibake(escapedDecoded);
}

// ===== EXTRACT DATA FROM API RESPONSE =====
// Response shape:
// { request_id, mode, line_count, transcription, lines: [{line_index, text, confidence}],
//   artifact_urls: { overlay, preprocessed, transcript, ... } }

function extractTranscriptionText(response, { preferOriginal = false } = {}) {
  if (!response) return null;
  if (preferOriginal && response.transcription_original) {
    return normalizeTranscriptionText(response.transcription_original);
  }
  if (response.transcription) return normalizeTranscriptionText(response.transcription);
  if (response.transcription_original) return normalizeTranscriptionText(response.transcription_original);
  if (response.lines && Array.isArray(response.lines)) {
    return normalizeTranscriptionText(response.lines.map((l) => l.text || '').join('\n'));
  }
  return null;
}

function extractTeluguTranscription(response) {
  if (!response) return null;
  if (response.transcription_original) return normalizeTranscriptionText(response.transcription_original);
  if (response.lines && Array.isArray(response.lines)) {
    return normalizeTranscriptionText(response.lines.map((l) => l.text || '').join('\n'));
  }
  return null;
}

function extractEnglishTranscription(response) {
  if (!response) return null;
  if (response.english_translation) return normalizeTranscriptionText(response.english_translation);
  if (response.english_transcription) return normalizeTranscriptionText(response.english_transcription);
  if (response.transcription) return normalizeTranscriptionText(response.transcription);
  return null;
}

function extractAvgConfidence(response) {
  if (!response) return null;
  if (response.lines && Array.isArray(response.lines) && response.lines.length > 0) {
    const sum = response.lines.reduce((acc, l) => acc + (l.confidence || 0), 0);
    return sum / response.lines.length;
  }
  return null;
}

function extractCharCount(text) {
  if (!text) return '—';
  const count = text.replace(/\s/g, '').length;
  return count.toLocaleString();
}

function normalizeArtifactUrl(url) {
  if (!url || typeof url !== 'string') return null;
  if (url.startsWith('data:')) return url;

  try {
    const parsed = new URL(url, window.location.origin);
    const pathWithQuery = `${parsed.pathname}${parsed.search}${parsed.hash}`;

    if (parsed.pathname.startsWith('/api/')) {
      return pathWithQuery;
    }

    const isLocalhost = parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost';
    if (isLocalhost) {
      return `/api${pathWithQuery}`;
    }
    if (parsed.pathname.startsWith('/files/')) {
      return `/api${pathWithQuery}`;
    }

    if (parsed.origin === window.location.origin && parsed.pathname.startsWith('/outputs/')) {
      return `/api/files${pathWithQuery.replace(/^\/outputs/, '')}`;
    }

    return parsed.toString();
  } catch {
    if (url.startsWith('/api/') || url.startsWith('/files/')) {
      return url.startsWith('/api/') ? url : `/api${url}`;
    }
    if (url.startsWith('/outputs/')) {
      return `/api/files${url.replace(/^\/outputs/, '')}`;
    }
    return url;
  }
}

function artifactPathToUrl(path) {
  if (!path || typeof path !== 'string') return null;
  const normalized = path.replace(/\\/g, '/');
  const marker = 'outputs/api/';
  const idx = normalized.indexOf(marker);
  const relative = idx >= 0 ? normalized.slice(idx + 'outputs'.length) : normalized;
  const safeRelative = relative.startsWith('/') ? relative : `/${relative}`;
  return normalizeArtifactUrl(`/api/files${safeRelative}`);
}

function coerceObject(value) {
  if (!value) return null;
  if (typeof value === 'object') return value;
  if (typeof value === 'string') {
    try {
      const parsed = JSON.parse(value);
      return typeof parsed === 'object' ? parsed : null;
    } catch {
      return null;
    }
  }
  return null;
}

function setIfPresent(selector, value) {
  const el = $(selector);
  if (el) el.textContent = value;
}

function pickArtifactUrl(...candidates) {
  for (const candidate of candidates) {
    const normalized = normalizeArtifactUrl(candidate);
    if (normalized) return normalized;
  }
  return null;
}

// ===== RESULTS PAGE =====
function showResults(elapsedTime, apiError) {
  switchPage('processing', 'results');

  // Set uploaded image
  const resultImg = $('#result-image');
  if (uploadedImage) {
    resultImg.src = uploadedImage;
  }

  // Ensure all image slots are visible when data is available
  setActiveImageTab('all');

  // Extract data from API response
  const teluguText = extractTeluguTranscription(apiResponse);

  currentTranscriptionLanguage = 'telugu';
  setLanguageToggle('telugu');
  updateTranscription('telugu');

  // Populate metadata bar
  const avgConf = apiResponse ? extractAvgConfidence(apiResponse) : null;
  setIfPresent('#meta-script', apiResponse ? 'Telugu' : 'N/A (Fallback)');
  setIfPresent('#meta-confidence', avgConf !== null ? (avgConf * 100).toFixed(1) + '%' : '—');
  setIfPresent('#meta-chars', extractCharCount(teluguText || MOCK_TRANSCRIPTIONS.sanskrit));
  setIfPresent('#meta-time', elapsedTime ? `${elapsedTime}s` : '—');

  // Populate extra metadata
  if (apiResponse) {
    setIfPresent('#meta-lines', apiResponse.line_count || '—');
    setIfPresent('#meta-mode', apiResponse.mode || '—');
    setIfPresent('#meta-reqid', apiResponse.request_id ? apiResponse.request_id.substring(0, 10) : '—');
  } else {
    setIfPresent('#meta-lines', '—');
    setIfPresent('#meta-mode', '—');
    setIfPresent('#meta-reqid', '—');
  }

  // Set up overlay / preprocessed images if available
  const overlayImg = $('#overlay-image');
  const preprocessedImg = $('#preprocessed-image');
  const overlayCell = $('#overlay-cell');
  const preprocessedCell = $('#preprocessed-cell');
  const overlayPlaceholder = $('#overlay-placeholder');
  const preprocessedPlaceholder = $('#preprocessed-placeholder');

  const artifactUrls = coerceObject(apiResponse?.artifact_urls);
  const artifacts = coerceObject(apiResponse?.artifacts);

  const overlayUrl = pickArtifactUrl(
    artifactUrls?.overlay,
    artifactUrls?.overlay_url,
    artifactUrls?.ocr_overlay,
    artifacts?.overlay,
    artifactPathToUrl(artifacts?.overlay),
    apiResponse?.overlay,
    apiResponse?.overlay_url
  );
  const preprocessedUrl = pickArtifactUrl(
    artifactUrls?.preprocessed,
    artifactUrls?.preprocessed_url,
    artifactUrls?.preprocess,
    artifacts?.preprocessed,
    artifactPathToUrl(artifacts?.preprocessed),
    apiResponse?.preprocessed,
    apiResponse?.preprocessed_url,
    apiResponse?.preprocess_url
  );

  if (overlayCell) overlayCell.classList.add('image-cell-empty');
  if (preprocessedCell) preprocessedCell.classList.add('image-cell-empty');
  if (overlayPlaceholder) {
    overlayPlaceholder.style.display = 'flex';
    overlayPlaceholder.textContent = 'Overlay not available';
  }
  if (preprocessedPlaceholder) {
    preprocessedPlaceholder.style.display = 'flex';
    preprocessedPlaceholder.textContent = 'Preprocessed not available';
  }
  if (overlayImg) {
    overlayImg.src = '';
    overlayImg.onerror = null;
    overlayImg.onload = null;
  }
  if (preprocessedImg) {
    preprocessedImg.src = '';
    preprocessedImg.onerror = null;
    preprocessedImg.onload = null;
  }

  if (overlayUrl) {
    overlayImg.src = overlayUrl;
    overlayImg.onload = () => {
      overlayCell?.classList.remove('image-cell-empty');
      if (overlayPlaceholder) overlayPlaceholder.style.display = 'none';
    };
    overlayImg.onerror = () => {
      if (overlayPlaceholder) overlayPlaceholder.textContent = 'Overlay failed to load';
    };
  } else if (overlayPlaceholder) {
    overlayPlaceholder.textContent = 'Overlay not available';
  }

  if (preprocessedUrl) {
    preprocessedImg.src = preprocessedUrl;
    preprocessedImg.onload = () => {
      preprocessedCell?.classList.remove('image-cell-empty');
      if (preprocessedPlaceholder) preprocessedPlaceholder.style.display = 'none';
    };
    preprocessedImg.onerror = () => {
      if (preprocessedPlaceholder) preprocessedPlaceholder.textContent = 'Preprocessed failed to load';
    };
  } else if (preprocessedPlaceholder) {
    preprocessedPlaceholder.textContent = 'Preprocessed not available';
  }

  // Show error notice if API failed
  const errorNotice = $('#api-error-notice');
  if (apiError) {
    if (errorNotice) {
      errorNotice.style.display = 'flex';
      errorNotice.querySelector('.error-msg').textContent =
        `Backend unavailable. Showing demo data. (${apiError.message})`;
    }
  } else {
    if (errorNotice) errorNotice.style.display = 'none';
  }

  zoomLevel = 1;
  resultImg.style.transform = `scale(${zoomLevel})`;
}

// ===== IMAGE VIEW TABS =====
function setActiveImageTab(tab) {
  // All images are shown side by side now.
  $('#result-image').style.display = 'block';
  $('#overlay-image').style.display = 'block';
  $('#preprocessed-image').style.display = 'block';
}

// ===== UPDATE TRANSCRIPTION TEXT =====
function updateTranscription(lang) {
  const container = $('#transcription-text');
  container.innerHTML = '';
  container.style.opacity = '0';
  container.style.transition = 'opacity 0.5s';

  setTimeout(() => {
    let text = '';
    currentTranscriptionLanguage = lang === 'english' ? 'english' : 'telugu';

    if (currentTranscriptionLanguage === 'telugu') {
      text = extractTeluguTranscription(apiResponse) || MOCK_TRANSCRIPTIONS.sanskrit;
    } else {
      text = extractEnglishTranscription(apiResponse) || MOCK_TRANSCRIPTIONS.english;
    }

    container.textContent = text;
    container.style.opacity = '1';
  }, 200);
}

function setLanguageToggle(lang) {
  $$('.lang-toggle-btn').forEach((btn) => {
    const active = btn.dataset.lang === lang;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-selected', active ? 'true' : 'false');
  });
}

function renderLineByLineTranscription(container, lines) {
  container.innerHTML = '';
  lines.forEach((line) => {
    const lineEl = document.createElement('div');
    lineEl.className = 'transcription-line';

    const textSpan = document.createElement('span');
    textSpan.className = 'line-text';
    textSpan.textContent = line.text;

    const metaRow = document.createElement('div');
    metaRow.className = 'line-meta';

    const indexSpan = document.createElement('span');
    indexSpan.className = 'line-index';
    indexSpan.textContent = `L${line.line_index}`;

    const confWrap = document.createElement('div');
    confWrap.className = 'line-conf-wrap';

    const confBar = document.createElement('div');
    confBar.className = 'line-conf-bar';
    const pct = (line.confidence * 100);
    confBar.style.width = pct + '%';
    // Color: green if >80%, amber if >60%, red if <60%
    confBar.style.background = pct > 80 ? '#4A7A5B' : pct > 60 ? 'var(--saffron)' : '#8B3A2A';

    const confLabel = document.createElement('span');
    confLabel.className = 'line-conf-label';
    confLabel.textContent = pct.toFixed(1) + '%';

    confWrap.appendChild(confBar);

    metaRow.appendChild(indexSpan);
    metaRow.appendChild(confWrap);
    metaRow.appendChild(confLabel);

    lineEl.appendChild(textSpan);
    lineEl.appendChild(metaRow);
    container.appendChild(lineEl);
  });
}

async function getJsPdf() {
  const module = await import(
    /* @vite-ignore */ 'https://cdn.jsdelivr.net/npm/jspdf@2.5.1/dist/jspdf.umd.min.js'
  );
  if (module?.jsPDF) return module.jsPDF;
  if (module?.jspdf?.jsPDF) return module.jspdf.jsPDF;
  if (window?.jspdf?.jsPDF) return window.jspdf.jsPDF;
  throw new Error('jsPDF failed to load');
}

const TELUGU_FONT_URLS = [
  'https://cdn.jsdelivr.net/gh/googlefonts/noto-fonts@main/hinted/ttf/NotoSansTelugu/NotoSansTelugu-Regular.ttf',
  'https://raw.githubusercontent.com/googlefonts/noto-fonts/main/hinted/ttf/NotoSansTelugu/NotoSansTelugu-Regular.ttf',
];

let teluguFontBase64Promise = null;
let teluguFontRegistered = false;

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  const chunkSize = 0x8000;
  let binary = '';
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const chunk = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...chunk);
  }
  return btoa(binary);
}

async function loadTeluguFontBase64() {
  if (teluguFontBase64Promise) return teluguFontBase64Promise;

  teluguFontBase64Promise = (async () => {
    for (const url of TELUGU_FONT_URLS) {
      try {
        const response = await fetch(url);
        if (!response.ok) continue;
        const buffer = await response.arrayBuffer();
        return arrayBufferToBase64(buffer);
      } catch {
        // Try the next mirror.
      }
    }
    throw new Error('Unable to load Telugu font for PDF export');
  })();

  return teluguFontBase64Promise;
}

async function ensureTeluguPdfFont(doc) {
  if (!doc?.addFileToVFS || !doc?.addFont || !doc?.setFont) return false;

  try {
    if (!teluguFontRegistered) {
      const base64Font = await loadTeluguFontBase64();
      doc.addFileToVFS('NotoSansTelugu-Regular.ttf', base64Font);
      doc.addFont('NotoSansTelugu-Regular.ttf', 'NotoSansTelugu', 'normal');
      teluguFontRegistered = true;
    }
    doc.setFont('NotoSansTelugu', 'normal');
    return true;
  } catch (err) {
    console.warn('Telugu font embedding failed:', err);
    return false;
  }
}

async function loadImageAsDataUrl(src) {
  if (!src) return null;
  if (src.startsWith('data:image/')) return src;

  const response = await fetch(src);
  if (!response.ok) return null;
  const blob = await response.blob();
  return await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => resolve(null);
    reader.readAsDataURL(blob);
  });
}

function initResults() {
  $$('.lang-toggle-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const lang = btn.dataset.lang === 'english' ? 'english' : 'telugu';
      setLanguageToggle(lang);
      updateTranscription(lang);
    });
  });

  const resultImg = $('#result-image');

  $('#btn-zoom-in')?.addEventListener('click', () => {
    zoomLevel = Math.min(zoomLevel + 0.25, 3);
    applyZoom();
  });

  $('#btn-zoom-out')?.addEventListener('click', () => {
    zoomLevel = Math.max(zoomLevel - 0.25, 0.5);
    applyZoom();
  });

  $('#btn-zoom-fit')?.addEventListener('click', () => {
    zoomLevel = 1;
    applyZoom();
  });

  function applyZoom() {
    // Apply zoom to whichever image is visible
    ['#result-image', '#overlay-image', '#preprocessed-image'].forEach((sel) => {
      const img = $(sel);
      if (img) img.style.transform = `scale(${zoomLevel})`;
    });
  }

  // Back button
  $('#results-back-btn')?.addEventListener('click', (e) => {
    e.preventDefault();
    cleanupResults();
    switchPage('results', 'landing');
  });

  // New upload
  $('#btn-new-upload')?.addEventListener('click', () => {
    cleanupResults();
    switchPage('results', 'landing');
    setTimeout(() => {
      $('#file-input').click();
    }, 600);
  });

  // Download PDF with image on top and transcription below
  $('#btn-download')?.addEventListener('click', async () => {
    try {
      const language = currentTranscriptionLanguage === 'english' ? 'english' : 'telugu';
      const text =
        language === 'telugu'
          ? extractTeluguTranscription(apiResponse) || MOCK_TRANSCRIPTIONS.sanskrit
          : extractEnglishTranscription(apiResponse) || MOCK_TRANSCRIPTIONS.english;

      const imageSrc = $('#result-image')?.src || null;
      const imageDataUrl = await loadImageAsDataUrl(imageSrc);
      const jsPDF = await getJsPdf();
      const doc = new jsPDF({ unit: 'pt', format: 'a4' });
      const pageWidth = doc.internal.pageSize.getWidth();
      const pageHeight = doc.internal.pageSize.getHeight();
      const margin = 36;
      let cursorY = margin;

      if (imageDataUrl) {
        const format = imageDataUrl.startsWith('data:image/png') ? 'PNG' : 'JPEG';
        const props = doc.getImageProperties(imageDataUrl);
        const maxWidth = pageWidth - margin * 2;
        const maxHeight = pageHeight * 0.45;
        const scale = Math.min(maxWidth / props.width, maxHeight / props.height);
        const imgWidth = props.width * scale;
        const imgHeight = props.height * scale;
        doc.addImage(imageDataUrl, format, margin, cursorY, imgWidth, imgHeight);
        cursorY += imgHeight + 24;
      }

      const teluguFontReady = language === 'telugu' ? await ensureTeluguPdfFont(doc) : false;
      if (!teluguFontReady) {
        doc.setFont('Times', 'Normal');
      }
      doc.setFontSize(12);
      const textWidth = pageWidth - margin * 2;
      const lines = doc.splitTextToSize(text, textWidth);
      doc.text(lines, margin, cursorY);
      doc.save(language === 'telugu' ? 'transcription_telugu_original.pdf' : 'transcription_english.pdf');
    } catch (err) {
      console.error('PDF download failed:', err);
      alert('PDF download failed. Please try again.');
    }
  });
}

function cleanupResults() {
  currentTranscriptionLanguage = 'telugu';
  setLanguageToggle('telugu');
  apiResponse = null;
  uploadedFile = null;
}

// ===== AMBIENT PARTICLES =====
function createAmbientParticles() {
  const count = 30;
  for (let i = 0; i < count; i++) {
    const particle = document.createElement('div');
    particle.className = 'ambient-particle';

    const x = Math.random() * 100;
    const y = Math.random() * 100;
    const size = Math.random() * 3 + 1;
    const duration = Math.random() * 15 + 10;
    const delay = Math.random() * 10;
    const dx = (Math.random() - 0.5) * 200;
    const dy = -(Math.random() * 200 + 50);
    const maxOpacity = Math.random() * 0.3 + 0.05;

    particle.style.left = x + '%';
    particle.style.top = y + '%';
    particle.style.width = size + 'px';
    particle.style.height = size + 'px';
    particle.style.setProperty('--duration', duration + 's');
    particle.style.setProperty('--delay', delay + 's');
    particle.style.setProperty('--dx', dx + 'px');
    particle.style.setProperty('--dy', dy + 'px');
    particle.style.setProperty('--max-opacity', maxOpacity);

    document.body.appendChild(particle);
  }
}

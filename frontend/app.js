/* TrendLine Quant Lab Frontend (Supports both Local FastAPI & Static GitHub Pages Mode) */

const IS_STATIC = Boolean(window.STATIC_MODE);

function safeSym(symbol) {
  return symbol.replaceAll("/", "_").replaceAll(".", "_").replaceAll("^", "IDX_").replaceAll("=", "_");
}

async function sha256Hex(str) {
  const buf = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(str));
  return Array.from(new Uint8Array(buf))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

const state = {
  assets: [],
  themes: [],
  strategies: [],
  exitRules: [],
  settings: null,
  selectedSymbol: "005930.KS",
  chartMarketFilter: "ALL",
  chartThemeFilter: "ALL",
  chartStrategy: "S5",
  exitRule: "default",
  chartYears: 6,
  shortWindow: 45,
  longWindow: 180,
  priceSource: "wick",
  scaleMode: "linear",
  researchMarket: "ALL",
  top30MarketFilter: "ALL",
  top30ThemeFilter: "ALL",
  top30RatingFilter: "ALL",
  top30OversoldOnly: false,
  top30RisingsOnly: false,
  scannerOversoldOnly: false,
  matrixThemeFilter: "ALL",
  scannerThemeFilter: "ALL",
  myHoldings: [], // [{ symbol, avgPrice, qty, buyDate, customStop }]
  myWatchlist: [], // [symbol, ...]
  scannerMap: {}, // symbol -> scanner item
  researchData: null,
  exitCompareData: null,
  scannerData: null,
  exitTestStrategy: "S3",
  matrixStrategy: "S5",
  scannerStrategy: "S5",
  chartPayload: null,
};

let tvChart = null;
let seriesMap = {};
let singleEquityChart = null;
let researchReturnChart = null;
let researchWinRateChart = null;

const $ = (id) => document.getElementById(id);

function showToast(msg, duration = 3200) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(el._timer);
  el._timer = setTimeout(() => el.classList.add("hidden"), duration);
}

function fmtPrice(val, currency = "USD") {
  if (val === null || val === undefined || Number.isNaN(val)) return "-";
  if (currency === "PT") return Number(val).toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (currency === "PCT") return Number(val).toFixed(2) + "%";
  if (currency === "KRW") return Math.round(val).toLocaleString("ko-KR") + "원";
  if (Math.abs(val) >= 100) return "$" + Number(val).toLocaleString("en-US", { maximumFractionDigits: 2 });
  if (Math.abs(val) >= 1) return "$" + Number(val).toFixed(2);
  return "$" + Number(val).toFixed(4);
}

function fmtPct(val, showPlus = true) {
  if (val === null || val === undefined || Number.isNaN(val)) return "-";
  const sign = showPlus && val > 0 ? "+" : "";
  return `${sign}${Number(val).toFixed(2)}%`;
}

function pctClass(val) {
  if (val > 0) return "pos";
  if (val < 0) return "neg";
  return "";
}

async function apiFetch(url, opts = {}) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

/* ==================== INIT ==================== */
async function ensureUnlocked(meta) {
  if (!IS_STATIC || !meta.passcode_required || !meta.passcode_sha256) return;
  const storageKey = "tlql_unlock_" + meta.passcode_sha256.slice(0, 12);
  if (localStorage.getItem(storageKey) === meta.passcode_sha256) return;

  const overlay = $("lockOverlay");
  const input = $("lockPassInput");
  const btn = $("lockUnlockBtn");
  const errEl = $("lockError");
  overlay.classList.remove("hidden");

  await new Promise((resolve) => {
    const attempt = async () => {
      const val = input.value.trim();
      if (!val) return;
      const hash = await sha256Hex(val);
      if (hash === meta.passcode_sha256) {
        localStorage.setItem(storageKey, hash);
        overlay.classList.add("hidden");
        resolve();
      } else {
        errEl.textContent = "비밀번호가 올바르지 않습니다.";
        input.value = "";
        input.focus();
      }
    };
    btn.onclick = attempt;
    input.onkeydown = (e) => {
      if (e.key === "Enter") attempt();
    };
    input.focus();
  });
}

function configureStaticModeUI(meta) {
  if (!IS_STATIC) return;
  $("syncBtn").style.display = "none";
  $("cacheStatusBadge").textContent = `매일 08:30·15:00 자동갱신 · ${meta.generated_at || ""}`;
  $("cacheStatusBadge").classList.add("ready");
  // Hide local-only controls that require live backend recomputation
  ["applyChartParamsBtn", "toggleCustomBuilderBtn", "refreshResearchBtn", "runScannerBtn", "sendAlertsNowBtn"].forEach((id) => {
    if ($(id)) $(id).style.display = "none";
  });
  const alertCard = document.querySelector(".alert-settings-card");
  if (alertCard) {
    alertCard.innerHTML = `
      <div class="card-title">🌐 클라우드 자동 알림 안내</div>
      <div class="cli-tip">
        <div class="cli-tip-title">매일 08:30 (미국·코인) · 평일 15:00 (한국·종합) 자동 실행</div>
        <p>GitHub Actions 클라우드 서버가 맥(Mac)이 꺼져 있어도 아침 8시 30분(미국·코인)과 평일 오후 3시(한국 장중 예비·종합)에 전체 종목을 최신화하고, 웹페이지 갱신 및 텔레그램 알림을 자동 발송합니다.</p>
        <p style="margin-top:6px;">텔레그램 토큰·비밀번호 변경은 GitHub 저장소 <b>Settings → Secrets → Actions</b>에서 언제든 수정할 수 있습니다.</p>
      </div>`;
  }
}

async function init() {
  bindEvents();
  try {
    const meta = IS_STATIC ? await apiFetch("./data/meta.json") : await apiFetch("/api/assets");
    await ensureUnlocked(meta);

    state.assets = meta.assets;
    state.themes = meta.themes || [];
    state.strategies = meta.strategies;
    state.exitRules = meta.exit_rules || [];
    state.settings = meta.settings;

    state.shortWindow = meta.settings.short_window || 45;
    state.longWindow = meta.settings.long_window || 180;
    state.priceSource = meta.settings.price_source || "wick";
    state.scaleMode = meta.settings.scale_mode || "linear";
    state.chartStrategy = meta.settings.active_strategy === "AUTO_BEST" ? "S3" : (meta.settings.active_strategy || "S3");
    state.exitRule = meta.settings.exit_rule || "default";
    state.matrixStrategy = state.chartStrategy;
    state.scannerStrategy = meta.settings.active_strategy || "AUTO_BEST";
    state.exitTestStrategy = state.chartStrategy;

    $("shortWinInput").value = state.shortWindow;
    $("longWinInput").value = state.longWindow;
    $("priceSourceSelect").value = state.priceSource;
    $("scaleModeSelect").value = state.scaleMode;
    $("nearPctInput").value = meta.settings.near_threshold_pct || 3.0;

    populateStrategySelects();
    populateExitSelects();
    populateThemeSelects();
    loadUserPortfolioStorage();
    populatePortfolioSymbolSelect();
    if (!IS_STATIC) {
      populateSettingsForm(meta.settings);
      updateCacheBadge(meta.cache);
    } else {
      configureStaticModeUI(meta);
    }
    renderAssetList();

    if (!IS_STATIC && meta.cache.cached === 0) {
      showToast("전체 종목 초기 데이터를 불러오는 중입니다...");
      await syncMarketData(false);
    }

    // Load Top 30 leaderboard first since it is the default landing tab
    await loadScanner();
    renderPortfolioTab();
  } catch (err) {
    showToast("초기화 오류: " + err.message, 5000);
  }
}

/* ==================== PORTFOLIO & WATCHLIST STORAGE ==================== */
const HOLDINGS_KEY = "tlql_holdings_v1";
const WATCHLIST_KEY = "tlql_watchlist_v1";

function loadUserPortfolioStorage() {
  try {
    state.myHoldings = JSON.parse(localStorage.getItem(HOLDINGS_KEY) || "[]");
    if (!Array.isArray(state.myHoldings)) state.myHoldings = [];
  } catch (_) {
    state.myHoldings = [];
  }
  try {
    state.myWatchlist = JSON.parse(localStorage.getItem(WATCHLIST_KEY) || "[]");
    if (!Array.isArray(state.myWatchlist)) state.myWatchlist = [];
  } catch (_) {
    state.myWatchlist = [];
  }
  updateNavHoldCount();
}

function saveUserPortfolioStorage() {
  localStorage.setItem(HOLDINGS_KEY, JSON.stringify(state.myHoldings));
  localStorage.setItem(WATCHLIST_KEY, JSON.stringify(state.myWatchlist));
  updateNavHoldCount();
}

function updateNavHoldCount() {
  if ($("navHoldCount")) $("navHoldCount").textContent = String(state.myHoldings.length);
}

function getHolding(symbol) {
  return state.myHoldings.find((h) => h.symbol === symbol) || null;
}

function isStarred(symbol) {
  return state.myWatchlist.includes(symbol);
}

function toggleStar(symbol) {
  if (isStarred(symbol)) {
    state.myWatchlist = state.myWatchlist.filter((s) => s !== symbol);
  } else {
    state.myWatchlist.push(symbol);
  }
  saveUserPortfolioStorage();
  updateChartPortfolioButtons();
  renderTop30Board();
  renderPortfolioTab();
  renderScannerView();
}

function populatePortfolioSymbolSelect() {
  const sel = $("pfSymbolSelect");
  if (!sel) return;
  sel.innerHTML = state.assets
    .map((a) => `<option value="${a.symbol}">[${a.market}] ${a.name} (${a.symbol}) · ${a.theme}</option>`)
    .join("");
}

function evaluateHoldingStatus(h, it) {
  if (!it) {
    return {
      code: "HOLD_OK",
      label: "🔵 보유중",
      badgeClass: "sig-HOLD",
      detail: "시세 불러오는 중",
      pnlPct: 0,
      pnlAmt: 0,
      dayAmt: 0,
      stopLoss: h.customStop || 0,
      target1: 0,
      alertLevel: 0,
    };
  }
  const avg = Number(h.avgPrice) || it.close;
  const qty = Number(h.qty) || 0;
  const pnlPct = avg > 0 ? ((it.close / avg) - 1) * 100 : 0;
  const pnlAmt = (it.close - avg) * qty;
  const prevClose = it.close / (1 + (it.change_pct || 0) / 100);
  const dayAmt = (it.close - prevClose) * qty;
  const tp = it.trade_plan || {};
  const stopLoss = h.customStop && Number(h.customStop) > 0 ? Number(h.customStop) : (tp.stop_loss || avg * 0.92);
  const target1 = tp.target_1 || avg * 1.18;

  // Personalized sell / hold rules strictly tied to user's actual held stock
  if (it.close <= stopLoss) {
    return {
      code: "SELL_STOP",
      label: "🔴 손절·매도 경보",
      badgeClass: "rate-SELL_WARN",
      detail: `손절가(${fmtPrice(stopLoss, it.currency)}) 하회`,
      pnlPct, pnlAmt, dayAmt, stopLoss, target1, alertLevel: 3,
    };
  }
  if (it.signal === "SELL" || (!it.above_ma200 && !it.above_ma20)) {
    return {
      code: "SELL_TREND",
      label: "🔴 추세이탈 매도권고",
      badgeClass: "rate-SELL_WARN",
      detail: it.signal === "SELL" ? it.reason : "MA200·MA20 모두 하회",
      pnlPct, pnlAmt, dayAmt, stopLoss, target1, alertLevel: 3,
    };
  }
  if (!it.above_ma20 && pnlPct < 0) {
    return {
      code: "SELL_WARN",
      label: "🟠 약세·매도검토",
      badgeClass: "rate-WATCH_BUY",
      detail: "MA20 이탈 + 손실 구간 (손절선 주시)",
      pnlPct, pnlAmt, dayAmt, stopLoss, target1, alertLevel: 2,
    };
  }
  if ((it.close >= target1 && pnlPct >= 10) || (it.rsi14 !== null && it.rsi14 >= 76 && pnlPct >= 12)) {
    return {
      code: "TAKE_PROFIT",
      label: "🟣 분할 익절 검토",
      badgeClass: "sig-HOLD",
      detail: it.rsi14 >= 76 ? `RSI 과열(${it.rsi14}) + 수익 +${pnlPct.toFixed(1)}%` : `1차 목표가 도달 (+${pnlPct.toFixed(1)}%)`,
      pnlPct, pnlAmt, dayAmt, stopLoss, target1, alertLevel: 1,
    };
  }
  return {
    code: "HOLD_OK",
    label: "🟢 정상 보유 유지",
    badgeClass: "rate-BUY",
    detail: it.above_ma200 ? "MA200 위 추세 유지" : "손절선 위 보유 유지",
    pnlPct, pnlAmt, dayAmt, stopLoss, target1, alertLevel: 0,
  };
}

function getDisplayRating(it) {
  // Personalized rule: Hold/Sell badges ONLY for user's own holdings!
  // Non-held stocks show clean buy/oversold/watch ratings.
  const h = getHolding(it.symbol);
  if (h) {
    const st = evaluateHoldingStatus(h, it);
    return {
      badgeClass: st.badgeClass,
      label: `${st.label} (${st.pnlPct >= 0 ? "+" : ""}${st.pnlPct.toFixed(1)}%)`,
      isHeld: true,
    };
  }
  if (it.rating === "STRONG_BUY") return { badgeClass: "rate-STRONG_BUY", label: "🔥 강력 매수", isHeld: false };
  if (it.rating === "BUY") return { badgeClass: "rate-BUY", label: "🟢 매수", isHeld: false };
  if (it.rating === "WATCH_BUY") return { badgeClass: "rate-WATCH_BUY", label: "🟡 매수 관심", isHeld: false };
  if (it.rsi14 !== null && it.rsi14 <= 36) return { badgeClass: "rsi-oversold", label: "💎 과매도 주시", isHeld: false };
  return { badgeClass: "rate-HOLD_WATCH", label: "⚪ 관망", isHeld: false };
}

function renderRsiBadge(it) {
  const rsi = it.rsi14;
  const wk = it.weekly_bull ? `<span class="pos" title="주봉 20주선 상승">주↗</span>` : `<span class="neg" title="주봉 20주선 약세">주↘</span>`;
  if (rsi === null || rsi === undefined) return `- ${wk}`;
  if (rsi <= 30) return `<span class="rsi-oversold">💎 ${rsi.toFixed(1)}</span> ${wk}`;
  if (rsi <= 36) return `<span class="rsi-oversold">💠 ${rsi.toFixed(1)}</span> ${wk}`;
  if (rsi <= 46) return `<span class="rsi-dip">${rsi.toFixed(1)}</span> ${wk}`;
  if (rsi >= 75) return `<span class="rsi-overbought">⚠️ ${rsi.toFixed(1)}</span> ${wk}`;
  return `<span class="muted">${rsi.toFixed(1)}</span> ${wk}`;
}

function updateCacheBadge(cache) {
  const badge = $("cacheStatusBadge");
  badge.textContent = `데이터 ${cache.cached}/${cache.total}종목 준비`;
  badge.classList.toggle("ready", cache.ready);
}

function populateStrategySelects(includeCustom = false) {
  const list = [...state.strategies];
  if (includeCustom) {
    list.push({ id: "S6", name: "커스텀 전략", short_name: "S6 커스텀" });
  }
  ["chartStrategySelect", "matrixStrategySelect", "scannerStrategySelect", "exitTestStrategySelect"].forEach((id) => {
    const sel = $(id);
    if (!sel) return;
    const prev = sel.value;
    let opts = id === "exitTestStrategySelect" ? state.strategies : list;
    if (id === "scannerStrategySelect") {
      opts = [{ id: "AUTO_BEST", name: "🏆 시장별 최적 자동매칭 (코스피·코스닥·미국·코인)" }, ...opts];
    }
    sel.innerHTML = opts
      .map((s) => `<option value="${s.id}">${s.id === "AUTO_BEST" ? s.name : s.id + ". " + s.name}</option>`)
      .join("");
    if (prev && opts.some((s) => s.id === prev)) {
      sel.value = prev;
    }
  });
  $("chartStrategySelect").value = state.chartStrategy;
  $("matrixStrategySelect").value = state.matrixStrategy;
  $("scannerStrategySelect").value = state.scannerStrategy;
  $("exitTestStrategySelect").value = state.exitTestStrategy;
}

function populateExitSelects() {
  ["chartExitSelect", "researchExitSelect", "scannerExitSelect"].forEach((id) => {
    const sel = $(id);
    if (!sel) return;
    sel.innerHTML = state.exitRules
      .map((e) => `<option value="${e.id}">${e.short_name}</option>`)
      .join("");
    sel.value = state.exitRule;
  });
}

function populateThemeSelects() {
  const html =
    `<option value="ALL">전체 테마 (10대 테마)</option>` +
    state.themes.map((t) => `<option value="${t.id}">${t.label}</option>`).join("");
  ["top30ThemeFilter", "chartThemeFilter", "matrixThemeFilter", "scannerThemeFilter"].forEach((id) => {
    const sel = $(id);
    if (sel) sel.innerHTML = html;
  });
}

function populateSettingsForm(settings) {
  const a = settings.alerts || {};
  $("cfgMacos").checked = !!a.macos_enabled;
  $("cfgNotifyNear").checked = a.notify_near_breakout !== false;
  $("cfgTelegram").checked = !!a.telegram_enabled;
  $("cfgTgToken").value = a.telegram_bot_token || "";
  $("cfgTgChatId").value = a.telegram_chat_id || "";
  $("cfgDiscord").checked = !!a.discord_enabled;
  $("cfgDiscordUrl").value = a.discord_webhook_url || "";
}

/* ==================== EVENTS ==================== */
function bindEvents() {
  setupChartFocus();
  setupFutures();
  setupDrawing();
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $("tab-" + btn.dataset.tab).classList.add("active");

      if (btn.dataset.tab === "top30") {
        if (!state.scannerData) await loadScanner();
        renderTop30Board();
      } else if (btn.dataset.tab === "portfolio") {
        if (!state.scannerData) await loadScanner();
        renderPortfolioTab();
      } else if (btn.dataset.tab === "research" && !state.researchData) {
        await loadResearch(false);
        await loadExitComparison();
      } else if (btn.dataset.tab === "scanner") {
        await loadScanner();
      } else if (btn.dataset.tab === "futures") {
        await loadFutures(false);
        reattachDrawings("futures");
        if (fut.chart) setTimeout(() => fut.chart.timeScale().fitContent(), 50);
      } else if (btn.dataset.tab === "chart") {
        reattachDrawings("stock");
        if (!state.chartPayload) {
          await loadChart(state.selectedSymbol);
        } else if (tvChart) {
          setTimeout(() => {
            const c = $("tvChartContainer");
            if (c && c.clientWidth > 0) tvChart.applyOptions({ width: c.clientWidth });
            tvChart.timeScale().fitContent();
          }, 50);
        }
      }
    });
  });

  $("syncBtn").addEventListener("click", () => syncMarketData(true));

  $("assetSearch").addEventListener("input", renderAssetList);
  $("chartThemeFilter").addEventListener("change", (e) => {
    state.chartThemeFilter = e.target.value;
    renderAssetList();
  });
  $("matrixThemeFilter").addEventListener("change", (e) => {
    state.matrixThemeFilter = e.target.value;
    renderAssetMatrix();
  });
  $("scannerThemeFilter").addEventListener("change", (e) => {
    state.scannerThemeFilter = e.target.value;
    renderScannerView();
  });

  $("top30MarketPills").addEventListener("click", (e) => {
    if (!e.target.classList.contains("pill")) return;
    $("top30MarketPills").querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    e.target.classList.add("active");
    state.top30MarketFilter = e.target.dataset.market;
    renderTop30Board();
  });
  $("top30ThemeFilter").addEventListener("change", (e) => {
    state.top30ThemeFilter = e.target.value;
    renderTop30Board();
  });
  $("top30RatingFilter").addEventListener("change", (e) => {
    state.top30RatingFilter = e.target.value;
    renderTop30Board();
  });
  $("top30OversoldOnly").addEventListener("change", (e) => {
    state.top30OversoldOnly = e.target.checked;
    renderTop30Board();
  });
  $("top30RisingsOnly").addEventListener("change", (e) => {
    state.top30RisingsOnly = e.target.checked;
    renderTop30Board();
  });
  $("scannerOversoldOnly").addEventListener("change", (e) => {
    state.scannerOversoldOnly = e.target.checked;
    renderScannerView();
  });

  // Portfolio & Chart buttons
  $("pfAddBtn").addEventListener("click", handleAddHolding);
  $("exportPortfolioBtn").addEventListener("click", exportPortfolioJson);
  $("importPortfolioBtn").addEventListener("click", importPortfolioJson);
  $("chartStarBtn").addEventListener("click", () => toggleStar(state.selectedSymbol));
  $("chartAddHoldingBtn").addEventListener("click", () => {
    const sym = state.selectedSymbol;
    const it = state.scannerMap[sym];
    $("pfSymbolSelect").value = sym;
    if (it) $("pfAvgPrice").value = it.close;
    document.querySelector('.tab-btn[data-tab="portfolio"]').click();
    $("pfAvgPrice").focus();
  });
  $("calcCapitalInput").addEventListener("input", renderTradePlanCard);
  $("calcRiskPctInput").addEventListener("input", renderTradePlanCard);
  $("chartMarketPills").addEventListener("click", (e) => {
    if (!e.target.classList.contains("pill")) return;
    $("chartMarketPills").querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    e.target.classList.add("active");
    state.chartMarketFilter = e.target.dataset.market;
    renderAssetList();
  });

  $("chartStrategySelect").addEventListener("change", (e) => {
    state.chartStrategy = e.target.value;
    loadChart(state.selectedSymbol);
  });

  $("chartExitSelect").addEventListener("change", (e) => {
    setGlobalExitRule(e.target.value, true, false);
  });

  $("researchExitSelect").addEventListener("change", (e) => {
    setGlobalExitRule(e.target.value, false, true);
  });

  $("scannerExitSelect").addEventListener("change", (e) => {
    setGlobalExitRule(e.target.value, false, false);
    loadScanner();
  });

  $("exitTestStrategySelect").addEventListener("change", (e) => {
    state.exitTestStrategy = e.target.value;
    loadExitComparison();
  });

  $("runExitCompareBtn").addEventListener("click", loadExitComparison);

  $("chartPeriodGroup").addEventListener("click", (e) => {
    if (!e.target.classList.contains("seg-btn")) return;
    $("chartPeriodGroup").querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
    e.target.classList.add("active");
    state.chartYears = Number(e.target.dataset.years);
    loadChart(state.selectedSymbol);
  });

  $("applyChartParamsBtn").addEventListener("click", () => {
    state.shortWindow = Number($("shortWinInput").value) || 45;
    state.longWindow = Number($("longWinInput").value) || 180;
    state.priceSource = $("priceSourceSelect").value;
    state.scaleMode = $("scaleModeSelect").value;
    state.researchData = null;
    loadChart(state.selectedSymbol);
  });

  ["togMA20", "togMA200", "togLongUpper", "togLongLower", "togShortUpper", "togShortLower", "togMarkers"].forEach((id) => {
    $(id).addEventListener("change", applyChartVisibility);
  });

  // Research tab events
  $("researchMarketPills").addEventListener("click", (e) => {
    if (!e.target.classList.contains("pill")) return;
    $("researchMarketPills").querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    e.target.classList.add("active");
    state.researchMarket = e.target.dataset.market;
    renderResearchViews();
    renderExitComparison();
  });

  $("refreshResearchBtn").addEventListener("click", () => loadResearch(false));
  $("toggleCustomBuilderBtn").addEventListener("click", () => {
    $("customBuilderPanel").classList.toggle("hidden");
  });
  $("runCustomBtn").addEventListener("click", () => loadResearch(true));

  $("matrixStrategySelect").addEventListener("change", (e) => {
    state.matrixStrategy = e.target.value;
    renderThemeSummary();
    renderAssetMatrix();
  });
  $("matrixSortSelect").addEventListener("change", renderAssetMatrix);

  // Scanner & Alerts
  $("scannerStrategySelect").addEventListener("change", (e) => {
    state.scannerStrategy = e.target.value;
    loadScanner();
  });
  $("runScannerBtn").addEventListener("click", loadScanner);
  $("sendAlertsNowBtn").addEventListener("click", sendAlertsNow);
  $("saveSettingsBtn").addEventListener("click", saveUserSettings);
  $("testAlertBtn").addEventListener("click", testAlert);
}

async function syncMarketData(force = false) {
  const btn = $("syncBtn");
  btn.disabled = true;
  btn.textContent = "⏳ 150종목 수집 중...";
  try {
    const res = await apiFetch(`/api/sync?force=${force}`, { method: "POST" });
    updateCacheBadge(res.cache);
    state.researchData = null;
    showToast(`시세 업데이트 완료 (${res.sync.updated.length}종목 갱신)`);
    await loadChart(state.selectedSymbol);
  } catch (err) {
    showToast("시세 업데이트 실패: " + err.message, 5000);
  } finally {
    btn.disabled = false;
    btn.textContent = "↻ 150종목 시세 최신화";
  }
}

/* ==================== TAB 1: CHART LAB ==================== */
function renderAssetList() {
  const q = $("assetSearch").value.trim().toLowerCase();
  const filtered = state.assets.filter((a) => {
    if (state.chartMarketFilter !== "ALL" && a.market !== state.chartMarketFilter) return false;
    if (state.chartThemeFilter !== "ALL" && a.theme !== state.chartThemeFilter) return false;
    if (
      q &&
      !a.name.toLowerCase().includes(q) &&
      !a.symbol.toLowerCase().includes(q) &&
      !(a.theme || "").toLowerCase().includes(q)
    ) {
      return false;
    }
    return true;
  });

  $("assetList").innerHTML = filtered
    .map(
      (a) => `
      <div class="asset-item ${a.symbol === state.selectedSymbol ? "active" : ""}" data-sym="${a.symbol}">
        <div>
          <div class="asset-item-name">${a.name}</div>
          <div class="asset-item-sym">${a.symbol} · ${a.theme || ""}</div>
        </div>
        <span class="mkt-tag mkt-${a.market}">${a.market}</span>
      </div>`
    )
    .join("");

  $("assetList").querySelectorAll(".asset-item").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedSymbol = el.dataset.sym;
      renderAssetList();
      loadChart(state.selectedSymbol);
    });
  });
}

async function loadChart(symbol) {
  try {
    let data;
    if (IS_STATIC) {
      const full = await apiFetch(`./data/charts/${safeSym(symbol)}.json`);
      // Client-side period slicing for 2Y / 4Y / 6Y in static mode
      const lastDateStr = full.candles[full.candles.length - 1]?.time || "2026-01-01";
      const d = new Date(lastDateStr);
      d.setFullYear(d.getFullYear() - state.chartYears);
      const cutoff = d.toISOString().slice(0, 10);
      data = {
        ...full,
        candles: full.candles.filter((x) => x.time >= cutoff),
        volumes: full.volumes.filter((x) => x.time >= cutoff),
        ma20: full.ma20.filter((x) => x.time >= cutoff),
        ma200: full.ma200.filter((x) => x.time >= cutoff),
      };
      if (full.recommended_rule) {
        $("chartStrategySelect").value = full.recommended_rule.strategy_id;
        $("chartExitSelect").value = full.recommended_rule.exit_rule;
      }
    } else {
      const qs = new URLSearchParams({
        strategy_id: state.chartStrategy,
        exit_rule: state.exitRule,
        years: state.chartYears,
        short_window: state.shortWindow,
        long_window: state.longWindow,
        price_source: state.priceSource,
        scale_mode: state.scaleMode,
      });
      data = await apiFetch(`/api/chart/${encodeURIComponent(symbol)}?${qs}`);
    }
    state.chartPayload = data;
    renderTradingViewChart(data);
    updateChartPortfolioButtons();
    renderTradePlanCard();
    renderSingleBacktestPanels(data);
  } catch (err) {
    showToast("차트 로딩 실패: " + err.message, 4500);
  }
}

function renderTradingViewChart(data) {
  const { asset, candles, volumes, ma20, ma200, trendlines, backtest } = data;
  $("chartAssetName").textContent = asset.name;
  $("chartAssetMeta").textContent = `${asset.symbol} · ${asset.market} · 일봉 (${asset.currency})`;

  const container = $("tvChartContainer");
  container.innerHTML = "";

  tvChart = LightweightCharts.createChart(container, {
    layout: {
      background: { type: "solid", color: "#05070a" },
      textColor: "#a0aec0",
      fontSize: 11.5,
    },
    grid: {
      vertLines: { color: "rgba(38, 49, 68, 0.45)", style: 2 },
      horzLines: { color: "rgba(38, 49, 68, 0.45)", style: 2 },
    },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: {
      borderColor: "#222c3c",
      mode: state.scaleMode === "log" ? 1 : 0,
    },
    timeScale: {
      borderColor: "#222c3c",
      timeVisible: false,
      rightOffset: 8,
    },
    autoSize: true,
  });

  const candleSeries = tvChart.addCandlestickSeries({
    upColor: "#26a69a",
    downColor: "#ef5350",
    borderUpColor: "#26a69a",
    borderDownColor: "#ef5350",
    wickUpColor: "#26a69a",
    wickDownColor: "#ef5350",
  });
  candleSeries.setData(candles);

  const volSeries = tvChart.addHistogramSeries({
    priceFormat: { type: "volume" },
    priceScaleId: "",
  });
  volSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });
  volSeries.setData(volumes);

  const ma20Series = tvChart.addLineSeries({
    color: "#2962ff",
    lineWidth: 2.5,
    priceLineVisible: true,
    lastValueVisible: true,
    title: "20일선",
  });
  ma20Series.setData(ma20);

  const ma200Series = tvChart.addLineSeries({
    color: "#00897b",
    lineWidth: 2.8,
    priceLineVisible: true,
    lastValueVisible: true,
    title: "200일선",
  });
  ma200Series.setData(ma200);

  const lineConfigs = {
    long_upper: { color: "#2979ff", lineWidth: 2.4, lineStyle: 0, title: "장기 상단" },
    long_lower: { color: "#00e676", lineWidth: 2.2, lineStyle: 0, title: "장기 하단" },
    short_upper: { color: "#ff9800", lineWidth: 1.8, lineStyle: 2, title: "단기 상단" },
    short_lower: { color: "#ba68c8", lineWidth: 1.8, lineStyle: 2, title: "단기 하단" },
  };

  seriesMap = { candleSeries, ma20Series, ma200Series };

  // Draw Stop-Loss & Target 1 price lines on chart from scanner trade plan
  const scanItem = state.scannerMap[asset.symbol];
  if (scanItem && scanItem.trade_plan) {
    const tp = scanItem.trade_plan;
    candleSeries.createPriceLine({
      price: tp.stop_loss,
      color: "#ef5350",
      lineWidth: 1,
      lineStyle: 2,
      axisLabelVisible: true,
      title: `손절 (${tp.stop_basis})`,
    });
    candleSeries.createPriceLine({
      price: tp.target_1,
      color: "#00e676",
      lineWidth: 1,
      lineStyle: 2,
      axisLabelVisible: true,
      title: `1차목표 (1:${tp.rr_ratio})`,
    });
  }
  const myH = getHolding(asset.symbol);
  if (myH && Number(myH.avgPrice) > 0) {
    candleSeries.createPriceLine({
      price: Number(myH.avgPrice),
      color: "#ffd54f",
      lineWidth: 2,
      lineStyle: 0,
      axisLabelVisible: true,
      title: "내 매수가",
    });
  }
  Object.entries(lineConfigs).forEach(([key, cfg]) => {
    const s = tvChart.addLineSeries({
      ...cfg,
      crosshairMarkerVisible: false,
      lastValueVisible: true,
      priceLineVisible: false,
    });
    if (trendlines[key] && trendlines[key].points) {
      s.setData(trendlines[key].points);
    }
    seriesMap[key] = s;
  });

  // Buy / Sell markers
  const markers = [];
  (backtest.trades || []).forEach((tr) => {
    markers.push({
      time: tr.entry_date,
      position: "belowBar",
      color: "#00e676",
      shape: "arrowUp",
      text: "매수",
    });
    if (!tr.open) {
      markers.push({
        time: tr.exit_date,
        position: "aboveBar",
        color: "#ef5350",
        shape: "arrowDown",
        text: `${tr.return_pct > 0 ? "+" : ""}${tr.return_pct}%`,
      });
    }
  });
  markers.sort((a, b) => (a.time > b.time ? 1 : -1));
  seriesMap._markers = markers;

  applyChartVisibility();

  // Crosshair OHLCV + MA legend
  const lastCandle = candles[candles.length - 1];
  const updateLegend = (c, m20v, m200v) => {
    if (!c) return;
    const cur = asset.currency;
    $("ohlcLegend").innerHTML =
      `<span>${c.time}</span> &nbsp;` +
      `시 <b>${fmtPrice(c.open, cur)}</b> · 고 <b>${fmtPrice(c.high, cur)}</b> · 저 <b>${fmtPrice(c.low, cur)}</b> · 종 <b class="${c.close >= c.open ? "pos" : "neg"}">${fmtPrice(c.close, cur)}</b>` +
      (m20v ? ` &nbsp;|&nbsp; <span style="color:#6997ff">MA20 ${fmtPrice(m20v, cur)}</span>` : "") +
      (m200v ? ` &nbsp;<span style="color:#26a69a">MA200 ${fmtPrice(m200v, cur)}</span>` : "");
  };
  updateLegend(lastCandle, ma20[ma20.length - 1]?.value, ma200[ma200.length - 1]?.value);

  tvChart.subscribeCrosshairMove((param) => {
    if (!param || !param.time) {
      updateLegend(lastCandle, ma20[ma20.length - 1]?.value, ma200[ma200.length - 1]?.value);
      return;
    }
    const c = param.seriesData.get(candleSeries);
    const m20v = param.seriesData.get(ma20Series)?.value;
    const m200v = param.seriesData.get(ma200Series)?.value;
    if (c) updateLegend({ ...c, time: param.time }, m20v, m200v);
  });

  // Trendline summary strip + MA200 slope state
  const cur = asset.currency;
  const lastClose = lastCandle ? lastCandle.close : 0;
  const m200s = data.ma200_status || {};
  const m200Badge =
    m200s.state === "up"
      ? `<span class="pos">MA200 상승 ↗ (${m200s.chg10_pct >= 0 ? "+" : ""}${m200s.chg10_pct}%)</span>`
      : m200s.state === "flat"
      ? `<span style="color:#ffd54f">MA200 평평 → (${m200s.chg10_pct}%)</span>`
      : m200s.state === "down"
      ? `<span class="neg">MA200 하락 ↘ (${m200s.chg10_pct}%)</span>`
      : `<span class="muted">MA200 계산중</span>`;
  const m200PosBadge = m200s.above ? `<span class="pos">위</span>` : `<span class="neg">아래</span>`;

  const fmtTL = (label, color, seg) => {
    if (!seg) return `<span><b style="color:${color}">${label}</b>: 계산불가</span>`;
    const diff = lastClose > 0 ? ((seg.end_price - lastClose) / lastClose) * 100 : 0;
    const dir = seg.direction === "down" ? "하락" : "상승";
    return `<span><b style="color:${color}">${label}</b>(${dir}): ${fmtPrice(seg.end_price, cur)} <span class="${diff <= 0 ? "pos" : "muted"}">(${diff >= 0 ? "+" : ""}${diff.toFixed(1)}%)</span></span>`;
  };
  $("trendlineInfoBar").innerHTML = [
    `<span><b>매매 필터</b>: 주가 ${m200PosBadge} · ${m200Badge}</span>`,
    fmtTL("장기 상단", "#2979ff", trendlines.long_upper),
    fmtTL("장기 하단", "#00e676", trendlines.long_lower),
    fmtTL("단기 상단", "#ff9800", trendlines.short_upper),
    fmtTL("단기 하단", "#ba68c8", trendlines.short_lower),
  ].join("");

  tvChart.timeScale().fitContent();

  updateFocusLabel();
  // 자동 추세선도 눌러서 고치거나 숨길 수 있게 (숨기기 = 위쪽 체크 끄기)
  const togs = { long_upper: "togLongUpper", long_lower: "togLongLower", short_upper: "togShortUpper", short_lower: "togShortLower" };
  const auto = Object.entries(togs).filter(([k]) => trendlines[k] && trendlines[k].points).map(([k, id]) => ({
    label: lineConfigs[k].title, color: lineConfigs[k].color, points: trendlines[k].points,
    visible: () => $(id).checked,
    hide: () => { $(id).checked = false; applyChartVisibility(); },
    back: `숨겼습니다 · 위쪽 "${lineConfigs[k].title}" 체크를 켜면 다시 보입니다`,
  }));
  attachDrawings(asset.symbol, candles, candleSeries, { auto });
}

// ==================== 직접 선 긋기 · 글씨 ====================
// 선과 글씨는 종목별로 이 브라우저(localStorage)에 저장됩니다.
// ▲매수·▼매도 태그를 찍으면 시간순으로 짝지어 차트 아래에 수익률을 계산합니다.
// 그린 것을 누르면 선택: 점이나 선을 끌어 옮기고, 작은 창에서 색·연장·글자 크기·삭제
const DRAW_KEY = "tl_drawings_v1";
const DRAW_TAG = { buy: { name: "매수", color: "#00e676" }, sell: { name: "매도", color: "#ff5252" } };
const isTag = (it) => it.type === "buy" || it.type === "sell";
const isBox = (it) => it.type === "text" || isTag(it);      // 덧그림으로 그리는 것 (선이 아닌 것)
const DRAW_COLORS = [
  ["#ff1744", "빨강"], ["#ff9100", "주황"], ["#ffeb3b", "노랑"], ["#b2ff59", "연두"],
  ["#00c853", "초록"], ["#40c4ff", "하늘"], ["#2979ff", "파랑"], ["#b388ff", "보라"],
  ["#ff4081", "분홍"], ["#a1662f", "갈색"], ["#9e9e9e", "회색"], ["#ffffff", "흰색"],
];
const draw = {
  tool: null,       // seg | ray | hline | text | buy | sell | erase
  color: "#ffeb3b",
  first: null,      // 첫 번째 점 {t, p}
  temp: null,       // 미리보기 시리즈
  items: [],        // {type, a, b, color, text, size, _obj}
  symbol: null,
  candles: [],
  idx: new Map(),
  series: null,
  chart: null,       // 지금 선을 긋는 차트 (주식 차트 또는 선물 차트)
  bar: null,         // 그 차트의 도구 막대
  container: null,
  isLog: false,
  hidden: [],        // 지금 차트 범위 밖이라 안 보이는 선 (저장은 유지)
  reg: new WeakMap(),
  sel: null,         // 선택한 선·글씨
  drag: null,        // 끌고 있는 상태
  dragEnd: 0,
  pop: null,         // 떠 있는 편집 창
  auto: [],          // 자동으로 그려진 추세선 [{label, color, points, visible(), hide()}]
  hist: {},          // 되돌리기 기록 (종목별)
  prim: null,
};

function loadAllDrawings() {
  try { return JSON.parse(localStorage.getItem(DRAW_KEY) || "{}"); } catch { return {}; }
}
function plainItem({ type, a, b, color, text, size }) {
  const o = { type, a: { ...a }, b: b ? { ...b } : null, color };
  if (type === "text") { o.text = text; o.size = size; }
  return o;
}
// 예전 코드가 매수·매도·글씨 단추를 추세선으로 잘못 저장한 것 → 보이던 대로 추세선으로
function repairDrawing(it) { return isBox(it) && it.b ? { ...it, type: "seg" } : it; }
function drawSnapshot() { return [...draw.hidden, ...draw.items].map(plainItem); }
function saveDrawings() {
  if (!draw.symbol) return;
  const all = loadAllDrawings();
  const list = drawSnapshot();
  renderTagResult();
  if (list.length) all[draw.symbol] = list; else delete all[draw.symbol];
  try { localStorage.setItem(DRAW_KEY, JSON.stringify(all)); } catch (e) { console.warn("그린 선 저장 실패", e); }
}
// 바꾸기 직전 모습을 기억 (되돌리기용, 종목마다 30번까지)
function pushHistory(snap = drawSnapshot()) {
  const h = draw.hist[draw.symbol] || (draw.hist[draw.symbol] = []);
  h.push(snap);
  if (h.length > 30) h.shift();
}

function drawIsLog() { return draw.isLog; }

// 두 점을 지나는 직선의 i번째 봉 위치 값 (로그 스케일이면 로그 기준 직선)
function lineValueAt(a, b, i) {
  const ia = draw.idx.get(a.t), ib = draw.idx.get(b.t);
  if (ia == null || ib == null || ia === ib) return null;
  const k = (i - ia) / (ib - ia);
  if (drawIsLog() && a.p > 0 && b.p > 0) return Math.exp(Math.log(a.p) + k * (Math.log(b.p) - Math.log(a.p)));
  return a.p + k * (b.p - a.p);
}

function linePoints(type, a, b) {
  const ia = draw.idx.get(a.t), ib = draw.idx.get(b.t);
  if (ia == null || ib == null || ia === ib) return null;
  const [p1, p2] = ia < ib ? [a, b] : [b, a];
  const pts = [{ time: p1.t, value: p1.p }, { time: p2.t, value: p2.p }];
  if (type === "ray") {
    const last = draw.candles.length - 1;
    const i2 = Math.max(ia, ib);
    if (last > i2) pts.push({ time: draw.candles[last].time, value: lineValueAt(a, b, last) });
  }
  return pts;
}

function makeLineSeries(color, dashed) {
  return draw.chart.addLineSeries({
    color, lineWidth: 2, lineStyle: dashed ? 2 : 0,
    lastValueVisible: false, priceLineVisible: false,
    crosshairMarkerVisible: false, autoscaleInfoProvider: () => null,
  });
}

function renderDrawItem(it) {
  if (isBox(it)) return draw.idx.has(it.a.t);      // 글씨는 아래 덧그림(primitive)이 그림
  if (it.type === "hline") {
    it._obj = draw.series.createPriceLine({
      price: it.a.p, color: it.color, lineWidth: 2, lineStyle: 0,
      axisLabelVisible: true, title: "내 선",
    });
  } else {
    const pts = linePoints(it.type, it.a, it.b);
    if (!pts) return false;
    it._obj = makeLineSeries(it.color, false);
    it._obj.setData(pts);
  }
  return true;
}

// 옮기거나 색을 바꾼 뒤 화면에 반영
function updateDrawItem(it) {
  if (it.type === "hline") it._obj.applyOptions({ price: it.a.p, color: it.color });
  else if (!isBox(it)) {
    const pts = linePoints(it.type, it.a, it.b);
    if (pts) { it._obj.applyOptions({ color: it.color }); it._obj.setData(pts); }
  }
  refreshDrawLayer();
}

function removeDrawObj(it) {
  if (!it._obj) return;
  try {
    if (it.type === "hline") draw.series.removePriceLine(it._obj);
    else draw.chart.removeSeries(it._obj);
  } catch (err) {
    // 지우기에 실패하면 저장된 선 기준으로 차트를 새로 그려 확실히 지웁니다
    console.warn("선 지우기 실패 → 차트 다시 그림", err);
    draw.needRedraw = true;
  }
  it._obj = null;
}

function redrawIfNeeded() {
  if (!draw.needRedraw) return;
  draw.needRedraw = false;
  if (draw.redraw) draw.redraw();
}

// 글씨와 선택 표시(동그란 손잡이)를 차트 위에 덧그림. 차트를 옮기거나 확대해도 함께 움직임
const DRAW_FONT = '"Pretendard", "Apple SD Gothic Neo", "Malgun Gothic", sans-serif';
// 매수는 아래에서 위로, 매도는 위에서 아래로 가리키는 이름표. 뾰족한 끝이 체결 가격
function drawTag(g, it, x, y, on) {
  it._box = null;
  if (x == null || y == null) return;
  const { name, color } = DRAW_TAG[it.type], up = it.type === "buy" ? 1 : -1, w = 40, h = 20, gap = 9;
  const top = up > 0 ? y + gap : y - gap - h;
  g.fillStyle = color;
  g.beginPath(); g.moveTo(x, y); g.lineTo(x - 6, y + up * gap); g.lineTo(x + 6, y + up * gap); g.closePath(); g.fill();
  g.fillRect(x - w / 2, top, w, h);
  g.fillStyle = "#05070a"; g.font = `700 12px ${DRAW_FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillText(name, x, top + h / 2 + 0.5);
  if (on) { g.strokeStyle = "#ffffff"; g.lineWidth = 2; g.strokeRect(x - w / 2, top, w, h); }
  it._box = { x: x - w / 2, y: Math.min(y, top), w, h: h + gap };
}
function makeDrawLayer(reg) {
  let update = null;
  const view = {
    zOrder: () => "top",
    renderer: () => ({
      draw: (target) => target.useMediaCoordinateSpace(({ context: g }) => {
        const mine = draw.chart === reg.chart;
        const X = (t) => reg.chart.timeScale().timeToCoordinate(t), Y = (p) => reg.series.priceToCoordinate(p);
        reg.items.forEach((it) => {
          if (isTag(it)) { drawTag(g, it, X(it.a.t), Y(it.a.p), mine && draw.sel === it); return; }
          if (it.type !== "text") return;
          const x = X(it.a.t), y = Y(it.a.p);
          it._box = null;
          if (x == null || y == null) return;
          const size = it.size || 14;
          g.font = `600 ${size}px ${DRAW_FONT}`;
          g.textBaseline = "middle";
          g.textAlign = "left";
          const w = g.measureText(it.text).width;
          it._box = { x: x - 4, y: y - size * 0.75, w: w + 8, h: size * 1.5 };
          g.fillStyle = "rgba(5,7,10,0.72)";
          g.fillRect(it._box.x, it._box.y, it._box.w, it._box.h);
          g.fillStyle = it.color;
          g.fillText(it.text, x, y);
          if (mine && draw.sel === it) { g.strokeStyle = "#2962ff"; g.lineWidth = 1.5; g.strokeRect(it._box.x, it._box.y, it._box.w, it._box.h); }
        });
        if (mine && draw.sel && (draw.sel.type === "seg" || draw.sel.type === "ray")) {
          [draw.sel.a, draw.sel.b].forEach((q) => {
            const x = X(q.t), y = Y(q.p);
            if (x == null || y == null) return;
            g.beginPath(); g.arc(x, y, 6, 0, Math.PI * 2);
            g.fillStyle = "#ffffff"; g.fill();
            g.lineWidth = 2.5; g.strokeStyle = "#2962ff"; g.stroke();
          });
        } else if (mine && draw.sel && draw.sel.type === "hline") {
          const y = Y(draw.sel.a.p);
          if (y != null) { g.fillStyle = "#ffffff"; g.strokeStyle = "#2962ff"; g.lineWidth = 2.5; g.beginPath(); g.arc(40, y, 6, 0, Math.PI * 2); g.fill(); g.stroke(); }
        }
      }),
    }),
  };
  return {
    attached: (p) => { update = p.requestUpdate; },
    detached: () => { update = null; },
    updateAllViews: () => {},
    paneViews: () => [view],
    // 스크린샷용: 차트 캡처에는 맨 위 덧그림이 빠지므로 같은 그림을 직접 그려 넣음
    paint: (g, w, h) => {
      g.save(); g.beginPath(); g.rect(0, 0, w, h); g.clip();
      view.renderer().draw({ useMediaCoordinateSpace: (f) => f({ context: g, mediaSize: { width: w, height: h } }) });
      g.restore();
    },
    refresh: () => { if (update) update(); },
  };
}
function refreshDrawLayer() { if (draw.prim) draw.prim.refresh(); }

function attachDrawings(symbol, candles, candleSeries, opts = {}) {
  const chart = opts.chart || tvChart;
  if (draw.temp && draw.chart) { try { draw.chart.removeSeries(draw.temp); } catch {} }
  deselectDrawing();
  draw.symbol = symbol;
  draw.candles = candles;
  draw.series = candleSeries;
  draw.chart = chart;
  draw.bar = opts.bar || $("drawBar");
  draw.container = opts.container || $("tvChartContainer");
  draw.isLog = opts.log != null ? opts.log : state.scaleMode === "log";
  draw.redraw = opts.redraw || (() => state.chartPayload && renderTradingViewChart(state.chartPayload));
  draw.idx = new Map(candles.map((c, i) => [c.time, i]));
  draw.auto = opts.auto || [];
  draw.first = null;
  draw.temp = null;
  const ctx = [symbol, candles, candleSeries, opts];
  if (opts.kind === "futures") draw.ctxFut = ctx; else draw.ctxStock = ctx;
  const known = draw.reg.get(chart);
  if (known && known.symbol === symbol) {
    // 이미 이 차트에 그려 둔 선이 있으면 그대로 사용
    draw.items = known.items;
    draw.hidden = known.hidden;
    draw.prim = known.prim;
  } else {
    const reg = { symbol, chart, series: candleSeries, items: [], hidden: [], prim: null };
    draw.items = reg.items;
    draw.hidden = reg.hidden;
    (loadAllDrawings()[symbol] || []).map(repairDrawing).forEach((it) => (renderDrawItem(it) ? draw.items : draw.hidden).push(it));
    reg.prim = draw.prim = makeDrawLayer(reg);
    candleSeries.attachPrimitive(reg.prim);
    draw.reg.set(chart, reg);
    chart.subscribeClick((p) => { if (draw.chart === chart) onDrawClick(p); });
    chart.subscribeCrosshairMove((p) => { if (draw.chart === chart) onDrawMove(p); });
  }
  setupDrawDrag(draw.container);
  renderTagResult();
  setDrawTool(draw.tool === "erase" ? "erase" : null);
}

// 탭을 오갈 때 선 긋기 대상을 보이는 차트로 바꿈
function reattachDrawings(kind) {
  const ctx = kind === "futures" ? draw.ctxFut : draw.ctxStock;
  if (ctx) attachDrawings(...ctx);
}

// 화면 위치 → {t, p} (자석: 가까운 봉의 고가/저가에 붙이기)
function pointFromParam(param, snap = true) {
  if (!param || !param.point || param.logical == null || !draw.candles.length) return null;
  const i = Math.max(0, Math.min(draw.candles.length - 1, Math.round(param.logical)));
  const c = draw.candles[i];
  let p = draw.series.coordinateToPrice(param.point.y);
  if (p == null) return null;
  const mag = draw.bar && draw.bar.querySelector(".draw-magnet input");
  if (snap && mag && mag.checked) {
    const yH = draw.series.priceToCoordinate(c.high), yL = draw.series.priceToCoordinate(c.low);
    const dH = Math.abs(param.point.y - yH), dL = Math.abs(param.point.y - yL);
    if (Math.min(dH, dL) <= 14) p = dH <= dL ? c.high : c.low;
  }
  return { t: c.time, p: Number(p.toPrecision(8)) };
}

function setDrawHint(txt) {
  const h = draw.bar && draw.bar.querySelector(".draw-hint");
  if (h) h.textContent = txt || "";
}
function drawCountHint() {
  return draw.items.length ? `그린 것 ${draw.items.length}개 · 누르면 수정·삭제` : "";
}

function setDrawTool(tool) {
  if (tool) deselectDrawing();
  draw.tool = tool;
  draw.first = null;
  drawMoveKey = "";
  cancelAnimationFrame(drawMoveRaf);
  if (draw.temp) { try { draw.chart.removeSeries(draw.temp); } catch {} draw.temp = null; }
  document.querySelectorAll(".draw-bar .draw-btn[data-tool]").forEach((b) =>
    b.classList.toggle("active", b.dataset.tool === tool && b.closest(".draw-bar") === draw.bar));
  const cont = draw.container;
  if (cont) cont.style.cursor = tool ? (tool === "erase" ? "not-allowed" : tool === "text" ? "text" : "crosshair") : "";
  const hints = {
    seg: "첫 번째 점을 클릭하세요 (Esc 취소)",
    ray: "첫 번째 점을 클릭하세요 — 오늘까지 연장됩니다 (Esc 취소)",
    hline: "수평선을 그을 가격을 클릭하세요 (Esc 취소)",
    text: "글씨를 넣을 곳을 클릭하세요 (Esc 취소)",
    buy: "매수할 봉을 클릭하세요 · 계속 찍을 수 있습니다 (Esc 종료)",
    sell: "매도할 봉을 클릭하세요 · 계속 찍을 수 있습니다 (Esc 종료)",
    erase: "지울 선이나 글씨를 클릭하세요 (Esc 종료)",
  };
  setDrawHint(tool ? hints[tool] : drawCountHint());
}

function distToSeg(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const L = dx * dx + dy * dy;
  let t = L ? ((px - x1) * dx + (py - y1) * dy) / L : 0;
  t = Math.max(0, Math.min(1, t));
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}

function distToPath(point, pts) {
  const ts = draw.chart.timeScale();
  let d = Infinity;
  for (let j = 0; j + 1 < pts.length; j++) {
    const x1 = ts.timeToCoordinate(pts[j].time), y1 = draw.series.priceToCoordinate(pts[j].value);
    const x2 = ts.timeToCoordinate(pts[j + 1].time), y2 = draw.series.priceToCoordinate(pts[j + 1].value);
    if ([x1, y1, x2, y2].some((v) => v == null)) continue;
    d = Math.min(d, distToSeg(point.x, point.y, x1, y1, x2, y2));
  }
  return d;
}

// 누른 자리에서 가장 가까운 선·글씨
function hitDrawing(point, tol = 10) {
  let best = null, bestD = tol;
  draw.items.forEach((it) => {
    let d = Infinity;
    if (it.type === "hline") {
      const y = draw.series.priceToCoordinate(it.a.p);
      if (y != null) d = Math.abs(point.y - y);
    } else if (isBox(it)) {
      const b = it._box;
      if (b && point.x >= b.x - 3 && point.x <= b.x + b.w + 3 && point.y >= b.y - 3 && point.y <= b.y + b.h + 3) d = 0;
    } else d = distToPath(point, linePoints(it.type, it.a, it.b) || []);
    if (d < bestD) { bestD = d; best = it; }
  });
  return best;
}
function hitAutoLine(point, tol = 7) {
  let best = null, bestD = tol;
  draw.auto.forEach((ln) => {
    if (!ln.visible()) return;
    const d = distToPath(point, ln.points || []);
    if (d < bestD) { bestD = d; best = ln; }
  });
  return best;
}

function deleteDrawing(it) {
  const k = draw.items.indexOf(it);
  if (k < 0) return;
  pushHistory();
  if (draw.sel === it) deselectDrawing();
  removeDrawObj(it);
  draw.items.splice(k, 1);
  saveDrawings();
  refreshDrawLayer();
  redrawIfNeeded();
}
function addDrawing(it) {
  const snap = drawSnapshot();
  if (!renderDrawItem(it)) return false;
  pushHistory(snap);
  draw.items.push(it);
  saveDrawings();
  refreshDrawLayer();
  return true;
}

// ---------- 매수·매도 태그 ----------
// 체결 가격은 그 봉의 저가~고가 안으로 (봉 밖 가격으로는 실제로 살 수 없으므로)
function tagPoint(pt) {
  const c = draw.candles[draw.idx.get(pt.t)];
  return { t: pt.t, p: Math.max(c.low, Math.min(c.high, pt.p)) };
}
// 시간순으로 짝짓기: 매수→매도는 롱, 매도→매수는 숏. 가지고 있을 때 같은 태그를 또 찍으면 나눠 사기(평균가)
function tagTrades() {
  const tags = [...draw.hidden, ...draw.items].filter(isTag).sort((x, y) => (x.a.t < y.a.t ? -1 : x.a.t > y.a.t ? 1 : 0));
  const out = [];
  let pos = null;
  tags.forEach((g) => {
    if (!pos) pos = { side: g.type, ps: [g.a.p], t: g.a.t };
    else if (pos.side === g.type) pos.ps.push(g.a.p);
    else {
      const e = pos.ps.reduce((x, y) => x + y, 0) / pos.ps.length, d = pos.side === "buy" ? 1 : -1;
      out.push({ d, n: pos.ps.length, t0: pos.t, t1: g.a.t, e, x: g.a.p, r: (d * (g.a.p - e) / Math.abs(e)) * 100 });
      pos = null;
    }
  });
  return { tags, out, pos };
}
function renderTagResult() {
  const cont = draw.container;
  if (!cont || !cont.parentElement) return;
  let el = cont._tagBox;
  const { tags, out, pos } = tagTrades();
  if (!el) {
    if (!tags.length) return;
    el = cont._tagBox = document.createElement("div");
    el.className = "tag-result";
    cont.insertAdjacentElement("afterend", el);
    el.addEventListener("click", (e) => {
      if (!e.target.closest("[data-act]") || draw.container !== cont) return;
      pushHistory();
      deselectDrawing();
      [draw.items, draw.hidden].forEach((L) => { for (let k = L.length - 1; k >= 0; k--) if (isTag(L[k])) L.splice(k, 1); });
      saveDrawings();
      refreshDrawLayer();
      setDrawHint("매매 태그를 모두 지웠습니다 · ↶ 되돌리기로 살릴 수 있습니다");
    });
  }
  el.style.display = tags.length ? "" : "none";
  if (!tags.length) return;
  const when = (t) => (typeof t === "number" ? new Date(t * 1000).toISOString().slice(5, 16).replace("T", " ") : t);
  const num = (v) => Number(v.toPrecision(7)).toLocaleString(), pct = (v) => `<b class="${v > 0 ? "pos" : v < 0 ? "neg" : ""}">${v > 0 ? "+" : ""}${v.toFixed(2)}%</b>`;
  const sum = out.reduce((x, y) => x + y.r, 0), last = draw.candles[draw.candles.length - 1];
  const open = pos ? (() => { const e = pos.ps.reduce((x, y) => x + y, 0) / pos.ps.length, d = pos.side === "buy" ? 1 : -1; return `<div>⏳ ${d > 0 ? "매수" : "매도"} 보유 중 ${num(e)}${pos.ps.length > 1 ? ` (${pos.ps.length}번 평균)` : ""} → 지금 ${num(last.close)} ${pct((d * (last.close - e) / Math.abs(e)) * 100)}</div>`; })() : "";
  el.innerHTML = `<div class="tag-sum"><b>🧪 내 매매 테스트</b> 끝난 매매 ${out.length}번`
    + (out.length ? ` · 이긴 것 ${out.filter((z) => z.r > 0).length}번 (${Math.round((out.filter((z) => z.r > 0).length / out.length) * 100)}%) · 합계 ${pct(sum)} · 1번 평균 ${pct(sum / out.length)}` : "")
    + ` <span class="muted">비용 빼기 전</span><button class="draw-btn" data-act="clear">매매 태그만 지우기</button></div>${open}`
    + out.slice(-30).reverse().map((z) => `<div>${z.d > 0 ? "🟢 매수→매도" : "🔴 매도→매수"} ${when(z.t0)} ${num(z.e)}${z.n > 1 ? ` (${z.n}번 평균)` : ""} → ${when(z.t1)} ${num(z.x)} ${pct(z.r)}</div>`).join("");
}

// ---------- 떠 있는 편집 창 ----------
function closeDrawPop() { if (draw.pop) { draw.pop.remove(); draw.pop = null; } }
function openDrawPop(html, point) {
  closeDrawPop();
  const el = document.createElement("div");
  el.className = "draw-pop";
  el.innerHTML = html;
  draw.container.appendChild(el);
  const W = draw.container.clientWidth, H = draw.container.clientHeight;
  el.style.left = `${Math.max(4, Math.min(W - el.offsetWidth - 4, point.x - el.offsetWidth / 2))}px`;
  const above = point.y - el.offsetHeight - 22;
  el.style.top = `${above > 4 ? above : Math.min(H - el.offsetHeight - 4, point.y + 22)}px`;
  draw.pop = el;
  return el;
}

function deselectDrawing() {
  closeDrawPop();
  if (draw.container) draw.container.style.touchAction = "";
  if (!draw.sel) return;
  draw.sel = null;
  refreshDrawLayer();
}

function selectDrawing(it, point) {
  draw.sel = it;
  draw.container.style.touchAction = "none";      // 손가락으로 선을 끌 때 화면이 같이 움직이지 않게
  refreshDrawLayer();
  const colors = DRAW_COLORS.map(([c, n]) => `<button class="draw-color${c === it.color ? " active" : ""}" data-c="${c}" style="background:${c}" title="${n}"></button>`).join("");
  const extra = isTag(it)
    ? `<button class="draw-btn" data-act="flip">${it.type === "buy" ? "▼ 매도로" : "▲ 매수로"} 바꾸기</button><button class="draw-btn" data-act="open">시가에</button><button class="draw-btn" data-act="last">종가에</button>`
    : it.type === "text"
    ? `<button class="draw-btn" data-act="edit">✎ 글 고치기</button><button class="draw-btn" data-act="small" title="작게">가−</button><button class="draw-btn" data-act="big" title="크게">가+</button>`
    : it.type === "hline" ? "" : `<button class="draw-btn" data-act="ray">${it.type === "ray" ? "╱ 연장 끄기" : "↗ 오늘까지 연장"}</button>`;
  const el = openDrawPop(`${isTag(it) ? `<b style="color:${DRAW_TAG[it.type].color}">${DRAW_TAG[it.type].name} ${Number(it.a.p.toPrecision(7)).toLocaleString()}</b>` : `<span class="draw-colors">${colors}</span>`}${extra}<button class="draw-btn draw-del" data-act="del">🗑 지우기</button><button class="draw-btn" data-act="close" title="닫기">✕</button>`, point);
  el.addEventListener("click", (e) => {
    const c = e.target.closest("[data-c]"), act = e.target.closest("[data-act]")?.dataset.act;
    if (c) {
      recolorDrawing(it, c.dataset.c);
    } else if (act === "del") { deleteDrawing(it); setDrawHint("지웠습니다 · ↶ 되돌리기로 살릴 수 있습니다"); }
    else if (act === "ray") { pushHistory(); it.type = it.type === "ray" ? "seg" : "ray"; updateDrawItem(it); saveDrawings(); selectDrawing(it, point); }
    else if (act === "small" || act === "big") { pushHistory(); it.size = Math.max(10, Math.min(40, (it.size || 14) + (act === "big" ? 3 : -3))); updateDrawItem(it); saveDrawings(); }
    else if (act === "edit") openTextInput(point, it.text, (v) => { pushHistory(); it.text = v; saveDrawings(); deselectDrawing(); refreshDrawLayer(); });
    else if (act === "flip" || act === "open" || act === "last") {
      pushHistory();
      if (act === "flip") it.type = it.type === "buy" ? "sell" : "buy";
      else { const k = draw.candles[draw.idx.get(it.a.t)]; it.a = { t: it.a.t, p: act === "open" ? k.open : k.close }; }
      updateDrawItem(it); saveDrawings(); selectDrawing(it, point);
    }
    else if (act === "close") deselectDrawing();
  });
  setDrawHint(isBox(it) || it.type === "hline" ? "끌어서 옮기세요 · Delete 지우기 · Esc 닫기" : "동그라미를 끌면 끝점, 선을 끌면 전체가 움직입니다 · Delete 지우기 · Esc 닫기");
}

// 글씨 입력 창 (Enter 저장, Esc 취소)
function openTextInput(point, value, done) {
  const el = openDrawPop(`<input type="text" class="draw-text-input" maxlength="80" placeholder="글씨를 쓰고 Enter" /><button class="draw-btn" data-act="ok">저장</button><button class="draw-btn" data-act="no">취소</button>`, point);
  const inp = el.querySelector("input");
  inp.value = value || "";
  const finish = (ok) => {
    const v = inp.value.trim();
    closeDrawPop();
    if (ok && v) done(v); else { deselectDrawing(); setDrawHint(drawCountHint()); }
  };
  inp.addEventListener("keydown", (e) => {
    e.stopPropagation();
    if (e.isComposing) return;      // 한글 조합 중의 Enter는 저장으로 보지 않음
    if (e.key === "Enter") { e.preventDefault(); finish(true); }
    if (e.key === "Escape") { e.preventDefault(); finish(false); }
  });
  el.addEventListener("click", (e) => { const a = e.target.closest("[data-act]")?.dataset.act; if (a) finish(a === "ok"); });
  inp.focus();
  inp.select();
}

// 자동으로 그려진 추세선: 숨기거나, 내 선으로 바꿔서 고치기
function selectAutoLine(ln, point) {
  const el = openDrawPop(`<b style="color:${ln.color}">${escHtml(ln.label)}</b><button class="draw-btn" data-act="mine">✎ 내 선으로 바꿔 고치기</button><button class="draw-btn draw-del" data-act="hide">🗑 숨기기</button><button class="draw-btn" data-act="close">✕</button>`, point);
  setDrawHint("자동으로 그려진 선입니다");
  el.addEventListener("click", (e) => {
    const act = e.target.closest("[data-act]")?.dataset.act;
    if (!act) return;
    closeDrawPop();
    if (act === "mine") {
      const pts = ln.points.filter((q) => draw.idx.has(q.time));
      const p = pts[0], r = pts[pts.length - 1];
      const it = p && r && p.time !== r.time ? { type: "seg", a: { t: p.time, p: p.value }, b: { t: r.time, p: r.value }, color: draw.color } : null;
      if (!it || !addDrawing(it)) { setDrawHint("이 선은 지금 보이는 기간 밖에서 시작해 바꿀 수 없습니다"); return; }
      ln.hide();
      selectDrawing(it, point);
    } else if (act === "hide") { ln.hide(); setDrawHint(ln.back || "숨겼습니다"); }
    else setDrawHint(drawCountHint());
  });
}

// ---------- 끌어서 옮기기 ----------
function setupDrawDrag(cont) {
  if (!cont || cont._drawDrag) return;
  cont._drawDrag = true;
  if (getComputedStyle(cont).position === "static") cont.style.position = "relative";
  const at = (e) => {
    const r = cont.getBoundingClientRect(), point = { x: e.clientX - r.left, y: e.clientY - r.top };
    return { point, logical: draw.chart.timeScale().coordinateToLogical(point.x) };
  };
  cont.addEventListener("pointerdown", (e) => {
    if (draw.container !== cont || !draw.sel || draw.tool || (draw.pop && draw.pop.contains(e.target)) || (e.button && e.button !== 0)) return;
    const q = at(e), it = draw.sel, ts = draw.chart.timeScale(), tol = e.pointerType === "touch" ? 22 : 11;
    let part = null;
    if (it.type === "seg" || it.type === "ray") {
      const dist = (z) => { const x = ts.timeToCoordinate(z.t), y = draw.series.priceToCoordinate(z.p); return x == null || y == null ? Infinity : Math.hypot(q.point.x - x, q.point.y - y); };
      const da = dist(it.a), db = dist(it.b);
      if (Math.min(da, db) <= tol) part = da <= db ? "a" : "b";
    }
    if (!part && hitDrawing(q.point, tol) === it) part = "all";
    if (!part) return;
    draw.drag = { id: e.pointerId, part, it, from: plainItem(it), l0: q.logical, p0: draw.series.coordinateToPrice(q.point.y), snap: drawSnapshot(), moved: false, x: e.clientX, y: e.clientY };
    draw.chart.applyOptions({ handleScroll: false, handleScale: false });      // 끄는 동안 차트는 고정
  }, true);
  window.addEventListener("pointermove", (e) => {
    const g = draw.drag;
    if (!g || g.id !== e.pointerId || draw.container !== cont) return;
    if (!g.moved && Math.hypot(e.clientX - g.x, e.clientY - g.y) < 4) return;
    if (!g.moved) { g.moved = true; closeDrawPop(); }
    const q = at(e), it = g.it, f = g.from, n = draw.candles.length;
    if (g.part !== "all") {
      const pt = pointFromParam(q), other = g.part === "a" ? it.b : it.a;
      if (pt && pt.t !== other.t) it[g.part] = pt;
    } else {
      const p = draw.series.coordinateToPrice(q.point.y);
      if (p == null || q.logical == null) return;
      const mv = (v) => Number((drawIsLog() && g.p0 > 0 && p > 0 ? v * (p / g.p0) : v + (p - g.p0)).toPrecision(8));
      if (it.type === "hline") it.a = { t: f.a.t, p: mv(f.a.p) };
      else {
        const ids = [f.a, f.b].filter(Boolean).map((z) => draw.idx.get(z.t));
        const k = Math.max(-Math.min(...ids), Math.min(n - 1 - Math.max(...ids), Math.round(q.logical - g.l0)));
        const sh = (z) => ({ t: draw.candles[draw.idx.get(z.t) + k].time, p: mv(z.p) });
        it.a = isTag(it) ? tagPoint(sh(f.a)) : sh(f.a);
        if (f.b) it.b = sh(f.b);
      }
    }
    updateDrawItem(it);
  });
  const end = (e) => {
    const g = draw.drag;
    if (!g || g.id !== e.pointerId || draw.container !== cont) return;
    draw.drag = null;
    draw.chart.applyOptions({ handleScroll: true, handleScale: true });
    if (!g.moved) return;
    draw.dragEnd = Date.now();
    pushHistory(g.snap);
    saveDrawings();
    selectDrawing(g.it, at(e).point);
  };
  window.addEventListener("pointerup", end);
  window.addEventListener("pointercancel", end);
}

function onDrawClick(param) {
  const snap = { point: param && param.point ? { ...param.point } : null, logical: param ? param.logical : null };
  setTimeout(() => handleDrawClick(snap), 0);
}

function handleDrawClick(param) {
  if (!draw.tool) {
    if (!param.point || Date.now() - draw.dragEnd < 250) return;
    const it = hitDrawing(param.point);
    if (it) { selectDrawing(it, param.point); return; }
    const had = draw.sel || draw.pop;
    deselectDrawing();
    const ln = hitAutoLine(param.point);
    if (ln) selectAutoLine(ln, param.point);
    else if (had) setDrawHint(drawCountHint());
    return;
  }
  if (draw.tool === "erase") {
    const it = param.point && hitDrawing(param.point);
    if (it) { deleteDrawing(it); setDrawHint(`지웠습니다 · 남은 것 ${draw.items.length}개 (Esc 종료)`); }
    return;
  }
  const pt = pointFromParam(param, draw.tool !== "text" && !DRAW_TAG[draw.tool]);
  if (!pt) return;
  if (DRAW_TAG[draw.tool]) {      // 태그는 도구를 켜 둔 채 계속 찍음
    addDrawing({ type: draw.tool, a: tagPoint(pt), b: null, color: DRAW_TAG[draw.tool].color });
    return;
  }
  if (draw.tool === "text") {
    setDrawTool(null);
    setDrawHint("글씨를 쓰고 Enter를 누르세요");
    openTextInput(param.point, "", (v) => {
      addDrawing({ type: "text", a: pt, b: null, color: draw.color, text: v, size: 14 });
      setDrawHint(drawCountHint());
    });
    return;
  }
  if (draw.tool === "hline") {
    addDrawing({ type: "hline", a: pt, b: null, color: draw.color });
    setDrawTool(null);
    return;
  }
  if (!draw.first) {
    draw.first = pt;
    setDrawHint("두 번째 점을 클릭하세요 (Esc 취소)");
    return;
  }
  if (draw.idx.get(pt.t) === draw.idx.get(draw.first.t)) {
    setDrawHint("같은 날짜입니다 — 다른 날짜를 클릭하세요");
    return;
  }
  addDrawing({ type: draw.tool, a: draw.first, b: pt, color: draw.color });
  setDrawTool(null);
}

// 차트 콜백 안에서 시리즈를 바로 바꾸면 콜백이 다시 불려 무한 반복되므로,
// 미리보기는 같은 점일 때 건너뛰고 다음 화면 갱신 때 한 번만 그립니다.
let drawMoveKey = "";
let drawMoveRaf = 0;
function onDrawMove(param) {
  if (!draw.first || (draw.tool !== "seg" && draw.tool !== "ray")) return;
  const pt = pointFromParam(param);
  if (!pt) return;
  const key = `${draw.tool}|${pt.t}|${pt.p}`;
  if (key === drawMoveKey) return;
  drawMoveKey = key;
  cancelAnimationFrame(drawMoveRaf);
  drawMoveRaf = requestAnimationFrame(() => {
    if (!draw.first) return;
    const pts = linePoints(draw.tool, draw.first, pt);
    if (!pts) return;
    if (!draw.temp) draw.temp = makeLineSeries(draw.color, true);
    draw.temp.setData(pts);
  });
}

// 마지막 작업(긋기·옮기기·색·글·지우기) 되돌리기
function undoDrawing() {
  const h = draw.hist[draw.symbol];
  setDrawTool(null);
  deselectDrawing();
  if (!h || !h.length) { setDrawHint("되돌릴 작업이 없습니다"); return; }
  const list = h.pop();
  draw.items.forEach(removeDrawObj);
  draw.items.length = 0;
  draw.hidden.length = 0;
  list.forEach((it) => (renderDrawItem(it) ? draw.items : draw.hidden).push(it));
  saveDrawings();
  refreshDrawLayer();
  redrawIfNeeded();
  setDrawHint("마지막 작업을 되돌렸습니다");
}

// ---------- 스크린샷 저장·복사 ----------
function shotTitle() {
  if (draw.bar && draw.bar.id === "futDrawBar") return $("futChartTitle").textContent.trim();
  return `${$("chartAssetName").textContent} · ${$("chartAssetMeta").textContent}`;
}
// 제목 + 지금 보이는 차트(선·글씨·태그 포함) + 매매 테스트 결과를 한 장으로
function makeChartShot() {
  deselectDrawing();
  const base = draw.chart.takeScreenshot(), k = window.devicePixelRatio || 1;
  const W = base.width / k, H = base.height / k, top = 46;
  const { tags, out, pos } = tagTrades(), foot = tags.length ? 32 : 0;
  const cv = document.createElement("canvas");
  cv.width = base.width; cv.height = Math.round((H + top + foot) * k);
  const g = cv.getContext("2d");
  g.fillStyle = "#0d121a"; g.fillRect(0, 0, cv.width, cv.height);
  g.drawImage(base, 0, Math.round(top * k));
  g.scale(k, k);
  g.save(); g.translate(0, top);
  if (draw.prim) draw.prim.paint(g, draw.chart.timeScale().width(), H - draw.chart.timeScale().height());
  g.restore();
  const r = draw.chart.timeScale().getVisibleRange();
  const day = (t) => (typeof t === "number" ? new Date(t * 1000).toISOString().slice(0, 10) : typeof t === "string" ? t : `${t.year}-${String(t.month).padStart(2, "0")}-${String(t.day).padStart(2, "0")}`);
  g.textBaseline = "middle"; g.textAlign = "left";
  g.fillStyle = "#e2e8f0"; g.font = `700 14px ${DRAW_FONT}`; g.fillText(shotTitle(), 12, 15, W - 24);
  g.fillStyle = "#8896aa"; g.font = `500 11.5px ${DRAW_FONT}`; g.fillText(r ? `${day(r.from)} ~ ${day(r.to)}` : "", 12, 34, W - 24);
  if (foot) {
    const sum = out.reduce((x, y) => x + y.r, 0), win = out.filter((z) => z.r > 0).length;
    g.fillStyle = "#e2e8f0"; g.font = `600 12.5px ${DRAW_FONT}`;
    g.fillText(`내 매매 테스트 · 끝난 매매 ${out.length}번${out.length ? ` · 이긴 것 ${win}번 · 합계 ${sum > 0 ? "+" : ""}${sum.toFixed(2)}% (비용 빼기 전)` : ""}${pos ? " · 보유 중 1건" : ""}`, 12, top + H + foot / 2, W - 24);
  }
  return cv;
}
function shotBlob() {
  const cv = makeChartShot();
  return new Promise((ok, no) => cv.toBlob((b) => (b ? ok(b) : no(new Error("그림을 만들지 못했습니다"))), "image/png"));
}
async function saveChartShot() {
  if (!draw.chart) return;
  try {
    const d = new Date(), z = (v) => String(v).padStart(2, "0");
    const name = `${shotTitle().replace(/[^\p{L}\p{N}=-]+/gu, "_").replace(/^_+|_+$/g, "").slice(0, 60)}_${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}${z(d.getSeconds())}.png`;
    const url = URL.createObjectURL(await shotBlob()), a = document.createElement("a");
    a.href = url; a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    setDrawHint("📷 차트 그림을 내려받았습니다 (다운로드 폴더)");
  } catch (e) { setDrawHint(`그림 저장에 실패했습니다: ${e.message}`); }
}
async function copyChartShot() {
  if (!draw.chart) return;
  if (!navigator.clipboard || !navigator.clipboard.write || !window.ClipboardItem) {
    setDrawHint("이 브라우저는 그림 복사를 지원하지 않습니다 · 📷 그림 저장을 눌러 주세요");
    return;
  }
  try {
    // 사파리는 누른 순간 바로 복사를 시작해야 하므로 그림을 기다리지 않고 약속(Promise)째 넘김
    await navigator.clipboard.write([new ClipboardItem({ "image/png": shotBlob() })]);
    setDrawHint("📋 복사했습니다 · 카톡·문서에 붙여넣기(Ctrl/Cmd+V) 하세요");
  } catch (e) { console.warn("그림 복사 실패", e); setDrawHint("복사하지 못했습니다 · 📷 그림 저장을 눌러 주세요"); }
}

function clearAllDrawings() {
    if (!draw.items.length) return;
    if (!confirm(`이 종목에 그린 선·글씨·매매 태그 ${draw.items.length}개를 모두 지울까요?`)) return;
    pushHistory();
    deselectDrawing();
    draw.items.forEach(removeDrawObj);
    draw.items.length = 0;
    draw.hidden.length = 0;
    saveDrawings();
    setDrawTool(null);
    refreshDrawLayer();
    redrawIfNeeded();
}

// 선·글씨 색 바꾸기 (편집 창과 도구 막대가 함께 사용)
function recolorDrawing(it, color) {
  if (it.color === color) return;
  pushHistory();
  it.color = color;
  updateDrawItem(it);
  saveDrawings();
  if (draw.pop) draw.pop.querySelectorAll("[data-c]").forEach((b) => b.classList.toggle("active", b.dataset.c === color));
}

function setupDrawing() {
  document.querySelectorAll(".draw-bar").forEach((bar) => {
    bar.querySelector(".draw-colors").innerHTML = DRAW_COLORS.map(([c, n]) =>
      `<button class="draw-color${c === draw.color ? " active" : ""}" data-color="${c}" style="background:${c}" title="${n}" aria-label="${n}"></button>`).join("");
    bar.addEventListener("click", (e) => {
      // 이 막대의 차트로 대상 맞추기
      if (bar.id === "futDrawBar" && draw.ctxFut && draw.bar !== bar) reattachDrawings("futures");
      if (bar.id === "drawBar" && draw.ctxStock && draw.bar !== bar) reattachDrawings("stock");
      const btn = e.target.closest(".draw-btn[data-tool]");
      if (btn) { setDrawTool(draw.tool === btn.dataset.tool ? null : btn.dataset.tool); return; }
      if (e.target.closest(".draw-shot")) { saveChartShot(); return; }
      if (e.target.closest(".draw-copy")) { copyChartShot(); return; }
      if (e.target.closest(".draw-undo")) { undoDrawing(); return; }
      if (e.target.closest(".draw-clear")) { clearAllDrawings(); return; }
      const col = e.target.closest(".draw-color");
      if (col) {
        draw.color = col.dataset.color;
        document.querySelectorAll(".draw-bar .draw-color").forEach((b) => b.classList.toggle("active", b.dataset.color === draw.color));
        if (draw.sel && !isTag(draw.sel)) recolorDrawing(draw.sel, draw.color);      // 선택한 선이 있으면 그 선도 바꿈
      }
    });
  });
  document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (!$("tab-chart")?.classList.contains("active") && !$("tab-futures")?.classList.contains("active")) return;
    if (e.key === "Escape" && draw.tool) { e.stopImmediatePropagation(); setDrawTool(null); return; }
    if (e.key === "Escape" && (draw.sel || draw.pop)) { e.stopImmediatePropagation(); deselectDrawing(); setDrawHint(drawCountHint()); return; }
    if ((e.key === "Delete" || e.key === "Backspace") && draw.sel) { e.preventDefault(); deleteDrawing(draw.sel); setDrawHint("지웠습니다 · ↶ 되돌리기로 살릴 수 있습니다"); return; }
    if ((e.ctrlKey || e.metaKey) && (e.key === "z" || e.key === "Z")) { e.preventDefault(); undoDrawing(); }
  }, true);
}

// ==================== 차트 크게 보기(전체화면) ====================
function isChartFocus() {
  return document.querySelector(".chart-main")?.classList.contains("focus");
}

function updateFocusLabel() {
  const el = $("focusAssetLabel");
  if (!el) return;
  const name = $("chartAssetName")?.textContent || "";
  const meta = $("chartAssetMeta")?.textContent || "";
  el.textContent = `${name}  ·  ${meta}  ▾`;
}

// ---- 크게 보기 화면의 종목 검색·선택 창 ----
const MARKET_KO = { KOSPI: "코스피", KOSDAQ: "코스닥", US: "미국", CRYPTO: "코인" };
let focusPickerMarket = "ALL";
let focusPickerIdx = 0;

function isFocusPickerOpen() {
  return $("focusPicker")?.classList.contains("open");
}

function renderFocusPicker() {
  const q = $("focusPickerInput").value.trim().toLowerCase();
  const list = state.assets.filter((a) => {
    if (focusPickerMarket !== "ALL" && a.market !== focusPickerMarket) return false;
    if (!q) return true;
    return (
      a.name.toLowerCase().includes(q) ||
      a.symbol.toLowerCase().includes(q) ||
      (a.theme || "").toLowerCase().includes(q)
    );
  });
  if (focusPickerIdx >= list.length) focusPickerIdx = Math.max(0, list.length - 1);
  $("focusPickerList").innerHTML = list.length
    ? list
        .map(
          (a, i) => `
      <div class="focus-picker-item ${i === focusPickerIdx ? "hover" : ""} ${a.symbol === state.selectedSymbol ? "current" : ""}" data-sym="${escHtml(a.symbol)}">
        <span class="fp-name">${escHtml(a.name)}</span>
        <span class="fp-sym">${escHtml(a.symbol)}${a.theme ? " · " + escHtml(a.theme) : ""}</span>
        <span class="mkt-tag mkt-${a.market}">${MARKET_KO[a.market] || a.market}</span>
      </div>`
        )
        .join("")
    : `<div class="focus-picker-empty">검색 결과가 없습니다</div>`;
  $("focusPickerList").querySelectorAll(".focus-picker-item").forEach((el) => {
    el.addEventListener("click", () => pickFocusAsset(el.dataset.sym));
  });
  const hov = $("focusPickerList").querySelector(".hover");
  if (hov) hov.scrollIntoView({ block: "nearest" });
}

function openFocusPicker(open) {
  const p = $("focusPicker");
  p.classList.toggle("open", open);
  if (open) {
    $("focusPickerInput").value = "";
    focusPickerIdx = 0;
    renderFocusPicker();
    setTimeout(() => $("focusPickerInput").focus(), 0);
  }
}

function pickFocusAsset(sym) {
  openFocusPicker(false);
  if (!sym || sym === state.selectedSymbol) return;
  state.selectedSymbol = sym;
  renderAssetList();
  loadChart(sym);
}

function setupFocusPicker() {
  $("focusAssetLabel").addEventListener("click", (e) => {
    e.stopPropagation();
    openFocusPicker(!isFocusPickerOpen());
  });
  $("focusPicker").addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => { if (isFocusPickerOpen()) openFocusPicker(false); });
  $("focusPickerInput").addEventListener("input", () => { focusPickerIdx = 0; renderFocusPicker(); });
  $("focusPickerInput").addEventListener("keydown", (e) => {
    const items = $("focusPickerList").querySelectorAll(".focus-picker-item");
    if (e.key === "ArrowDown") { e.preventDefault(); focusPickerIdx = Math.min(items.length - 1, focusPickerIdx + 1); renderFocusPicker(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); focusPickerIdx = Math.max(0, focusPickerIdx - 1); renderFocusPicker(); }
    else if (e.key === "Enter") { e.preventDefault(); if (items[focusPickerIdx]) pickFocusAsset(items[focusPickerIdx].dataset.sym); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); openFocusPicker(false); }
  });
  $("focusPickerPills").addEventListener("click", (e) => {
    if (!e.target.classList.contains("pill")) return;
    $("focusPickerPills").querySelectorAll(".pill").forEach((b) => b.classList.remove("active"));
    e.target.classList.add("active");
    focusPickerMarket = e.target.dataset.market;
    focusPickerIdx = 0;
    renderFocusPicker();
    $("focusPickerInput").focus();
  });
}

// ==================== 진짜 전체화면 (모니터 전체) ====================
function fsElement() {
  return document.fullscreenElement || document.webkitFullscreenElement || null;
}
function enterFullscreen(el) {
  const req = el.requestFullscreen || el.webkitRequestFullscreen;
  if (!req) return false;          // 아이폰 사파리 등: 창 안 크게 보기로 대신
  try {
    const r = req.call(el);
    if (r && r.catch) r.catch(() => {});
    return true;
  } catch { return false; }
}
function exitFullscreen() {
  if (!fsElement()) return;
  const ex = document.exitFullscreen || document.webkitExitFullscreen;
  try { const r = ex && ex.call(document); if (r && r.catch) r.catch(() => {}); } catch {}
}
// Esc 등으로 브라우저가 전체화면을 끝내면 크게 보기 상태도 같이 해제
["fullscreenchange", "webkitfullscreenchange"].forEach((evt) =>
  document.addEventListener(evt, () => {
    if (fsElement()) return;
    if (typeof isChartFocus === "function" && isChartFocus()) setChartFocus(false, true);
    if (typeof futIsFocus === "function" && futIsFocus()) futSetFocus(false, true);
  })
);

function setChartFocus(on, fromFsEvent = false) {
  const main = document.querySelector(".chart-main");
  if (!main) return;
  main.classList.toggle("focus", on);
  document.body.classList.toggle("chart-focus-mode", on);
  if (on) enterFullscreen(main);
  else if (!fromFsEvent) exitFullscreen();
  if (!on) { main.classList.remove("hide-tools"); openFocusPicker(false); }
  $("chartFocusBtn").textContent = on ? "✕ 전체화면 닫기" : "⛶ 차트 전체화면";
  $("focusToolsBtn").textContent = main.classList.contains("hide-tools") ? "⚙ 설정 보이기" : "⚙ 설정 숨기기";
  updateFocusLabel();
  // 크기가 바뀐 뒤 다시 맞춤
  setTimeout(() => { if (tvChart) tvChart.timeScale().fitContent(); }, 80);
}

function stepFocusAsset(dir) {
  const items = Array.from($("assetList").querySelectorAll(".asset-item"));
  if (!items.length) return;
  let idx = items.findIndex((el) => el.dataset.sym === state.selectedSymbol);
  idx = idx < 0 ? 0 : (idx + dir + items.length) % items.length;
  items[idx].click();
}

function setupChartFocus() {
  setupFocusPicker();
  $("chartFocusBtn").addEventListener("click", () => setChartFocus(!isChartFocus()));
  $("focusExitBtn").addEventListener("click", () => setChartFocus(false));
  $("focusPrevBtn").addEventListener("click", () => stepFocusAsset(-1));
  $("focusNextBtn").addEventListener("click", () => stepFocusAsset(1));
  $("focusFitBtn").addEventListener("click", () => tvChart && tvChart.timeScale().fitContent());
  $("focusToolsBtn").addEventListener("click", () => {
    const main = document.querySelector(".chart-main");
    main.classList.toggle("hide-tools");
    $("focusToolsBtn").textContent = main.classList.contains("hide-tools") ? "⚙ 설정 보이기" : "⚙ 설정 숨기기";
  });
  document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    const chartTabOn = $("tab-chart")?.classList.contains("active");
    if (e.key === "Escape" && isFocusPickerOpen()) { openFocusPicker(false); return; }
    if (e.key === "Escape" && isChartFocus()) { setChartFocus(false); return; }
    if (e.key === "/" && isChartFocus()) { e.preventDefault(); openFocusPicker(true); return; }
    if (!chartTabOn) return;
    if ((e.key === "f" || e.key === "F" || e.key === "ㄹ") && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      setChartFocus(!isChartFocus());
    } else if (isChartFocus() && e.key === "ArrowLeft" && e.shiftKey) {
      stepFocusAsset(-1);
    } else if (isChartFocus() && e.key === "ArrowRight" && e.shiftKey) {
      stepFocusAsset(1);
    }
  });
}

function applyChartVisibility() {
  if (!seriesMap.candleSeries) return;
  seriesMap.ma20Series.applyOptions({ visible: $("togMA20").checked });
  seriesMap.ma200Series.applyOptions({ visible: $("togMA200").checked });
  seriesMap.long_upper.applyOptions({ visible: $("togLongUpper").checked });
  seriesMap.long_lower.applyOptions({ visible: $("togLongLower").checked });
  seriesMap.short_upper.applyOptions({ visible: $("togShortUpper").checked });
  seriesMap.short_lower.applyOptions({ visible: $("togShortLower").checked });
  seriesMap.candleSeries.setMarkers($("togMarkers").checked ? seriesMap._markers || [] : []);
}

function renderSingleBacktestPanels(data) {
  const { asset, backtest, multi_period } = data;
  $("singleMultiPeriodGrid").innerHTML = ["2Y", "4Y", "6Y"]
    .map((pk) => {
      const m = multi_period[pk];
      if (!m || m.error) return `<div class="mini-kpi"><div class="mini-kpi-head">${pk}</div>-</div>`;
      return `
        <div class="mini-kpi">
          <div class="mini-kpi-head">
            <span>${pk.replace("Y", "년")} 성과</span>
            <span>승률 ${m.win_rate_pct}%</span>
          </div>
          <div class="mini-kpi-val ${pctClass(m.total_return_pct)}">${fmtPct(m.total_return_pct)}</div>
          <div class="mini-kpi-sub">단순보유 ${fmtPct(m.bnh_return_pct)} · MDD ${m.mdd_pct}% · ${m.total_signals}회</div>
        </div>`;
    })
    .join("");

  // Equity curve
  const eq = backtest.equity_curve || [];
  if (singleEquityChart) singleEquityChart.destroy();
  singleEquityChart = new Chart($("singleEquityChart"), {
    type: "line",
    data: {
      labels: eq.map((p) => p.time),
      datasets: [
        {
          label: `${backtest.strategy_id} 전략 누적수익(%)`,
          data: eq.map((p) => p.strategy),
          borderColor: "#2979ff",
          backgroundColor: "rgba(41, 121, 255, 0.12)",
          fill: true,
          borderWidth: 2,
          pointRadius: 0,
        },
        {
          label: "단순 보유(Buy & Hold %)",
          data: eq.map((p) => p.bnh),
          borderColor: "#78909c",
          borderDash: [4, 4],
          borderWidth: 1.5,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#b7c6de", font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#7f8fa6", maxTicksLimit: 6 }, grid: { display: false } },
        y: { ticks: { color: "#7f8fa6", callback: (v) => v + "%" }, grid: { color: "rgba(34,44,60,0.5)" } },
      },
    },
  });

  // Trades table
  const trades = backtest.trades || [];
  $("tradesCountBadge").textContent = `총 ${trades.length}건 · 승률 ${backtest.win_rate_pct}%`;
  if (trades.length === 0) {
    $("tradesTableBody").innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center;padding:24px;">선택한 기간에 발생한 매매 신호가 없습니다.</td></tr>`;
  } else {
    $("tradesTableBody").innerHTML = [...trades]
      .reverse()
      .map(
        (tr) => `
        <tr>
          <td>${tr.entry_date}</td>
          <td>${tr.open ? '<span class="sig-badge sig-BUY">보유중</span>' : tr.exit_date}</td>
          <td class="num">${fmtPrice(tr.entry_price, asset.currency)}</td>
          <td class="num">${fmtPrice(tr.exit_price, asset.currency)}</td>
          <td class="num ${pctClass(tr.return_pct)}">${fmtPct(tr.return_pct)}</td>
          <td class="muted">${tr.entry_reason} → ${tr.exit_reason}</td>
        </tr>`
      )
      .join("");
  }
}

/* ==================== TAB 2: 30-ASSET RESEARCH ==================== */
async function loadResearch(includeCustom = false) {
  const btn = includeCustom ? $("runCustomBtn") : $("refreshResearchBtn");
  btn.disabled = true;
  const orig = btn.textContent;
  btn.textContent = "⏳ 30종목 2·4·6년 계산 중...";
  try {
    let data;
    if (includeCustom) {
      const payload = {
        short_window: state.shortWindow,
        long_window: state.longWindow,
        price_source: state.priceSource,
        scale_mode: state.scaleMode,
        custom_params: {
          horizon: $("cpHorizon").value,
          require_descending: $("cpReqDesc").checked,
          ma200_filter: $("cpMa200").value,
          ma20_filter: $("cpMa20").checked,
          ma20_rising: $("cpMa20Rising").checked,
          vol_mult: Number($("cpVolMult").value) || 1.0,
          confirm_bars: Number($("cpConfirm").value) || 1,
          exit_mode: $("cpExitMode").value,
          stop_loss_pct: Number($("cpStopLoss").value) || 0,
          take_profit_pct: Number($("cpTakeProfit").value) || 0,
        },
      };
      data = await apiFetch("/api/research/custom", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      populateStrategySelects(true);
      state.matrixStrategy = "S6";
      $("matrixStrategySelect").value = "S6";
      showToast("S6 커스텀 전략 30종목 백테스트 완료!");
    } else if (IS_STATIC) {
      data = await apiFetch(`./data/research_${state.exitRule || "default"}.json`);
      populateStrategySelects(false);
    } else {
      const qs = new URLSearchParams({
        short_window: state.shortWindow,
        long_window: state.longWindow,
        price_source: state.priceSource,
        scale_mode: state.scaleMode,
        exit_rule: state.exitRule,
      });
      data = await apiFetch(`/api/research?${qs}`);
      populateStrategySelects(false);
    }
    state.researchData = data;
    renderResearchViews();
  } catch (err) {
    showToast("연구 계산 오류: " + err.message, 5000);
  } finally {
    btn.disabled = false;
    btn.textContent = orig;
  }
}

function renderResearchViews() {
  if (!state.researchData) return;
  const { recommendations, strategies } = state.researchData;
  const mkt = state.researchMarket;
  const scopeNames = {
    ALL: "전체 전체 종목",
    KOSPI: "코스피 70종목",
    KOSDAQ: "코스닥 70종목",
    US: "미국주식 80종목",
    CRYPTO: "코인 30종목",
  };
  $("researchScopeLabel").textContent = `${scopeNames[mkt] || mkt} 기준 (왕복 수수료 0.2% 반영)`;

  // Recommendation cards
  const cardDefs = [
    { key: "ALL", title: "🏆 전체 전체 종목 최적", highlight: true },
    { key: "KOSPI", title: "🇰🇷 코스피 70 최적" },
    { key: "KOSDAQ", title: "🚀 코스닥 70 최적" },
    { key: "US", title: "🇺🇸 미국 80 최적" },
    { key: "CRYPTO", title: "🪙 코인 30 최적" },
  ];
  $("recommendationCards").innerHTML = cardDefs
    .map((c) => {
      const r = recommendations[c.key];
      return `
        <div class="rec-card ${c.highlight ? "highlight" : ""}">
          <div class="rec-label">${c.title}</div>
          <div class="rec-name">${r.strategy_id}. ${r.strategy_name}</div>
          <div class="rec-stats">
            <span>6년 승률 <b>${r.avg_win_rate_6y}%</b></span>
            <span>2년 <b class="${pctClass(r.avg_return_2y)}">${fmtPct(r.avg_return_2y)}</b></span>
            <span>4년 <b class="${pctClass(r.avg_return_4y)}">${fmtPct(r.avg_return_4y)}</b></span>
            <span>6년 <b class="${pctClass(r.avg_return_6y)}">${fmtPct(r.avg_return_6y)}</b></span>
          </div>
          <button class="btn btn-secondary btn-sm apply-best-btn" data-sid="${r.strategy_id}" style="margin-top:4px;">
            🔔 이 전략으로 알림 적용
          </button>
        </div>`;
    })
    .join("");

  $("recommendationCards").querySelectorAll(".apply-best-btn").forEach((b) => {
    b.addEventListener("click", () => applyStrategyToScanner(b.dataset.sid));
  });

  // Charts: 2Y / 4Y / 6Y Return & Win Rate
  const labels = strategies.map((s) => s.short_name);
  const bnh2 = strategies[0]?.periods["2Y"][mkt]?.avg_bnh_pct ?? 0;
  const bnh4 = strategies[0]?.periods["4Y"][mkt]?.avg_bnh_pct ?? 0;
  const bnh6 = strategies[0]?.periods["6Y"][mkt]?.avg_bnh_pct ?? 0;

  if (researchReturnChart) researchReturnChart.destroy();
  researchReturnChart = new Chart($("researchReturnChart"), {
    type: "bar",
    data: {
      labels: [...labels, "단순보유(B&H)"],
      datasets: [
        {
          label: "2년 평균 수익률(%)",
          data: [...strategies.map((s) => s.periods["2Y"][mkt].avg_return_pct), bnh2],
          backgroundColor: "rgba(41, 121, 255, 0.78)",
        },
        {
          label: "4년 평균 수익률(%)",
          data: [...strategies.map((s) => s.periods["4Y"][mkt].avg_return_pct), bnh4],
          backgroundColor: "rgba(0, 188, 212, 0.78)",
        },
        {
          label: "6년 평균 수익률(%)",
          data: [...strategies.map((s) => s.periods["6Y"][mkt].avg_return_pct), bnh6],
          backgroundColor: "rgba(0, 230, 118, 0.78)",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#c5d1e6" } } },
      scales: {
        x: { ticks: { color: "#b7c6de" }, grid: { display: false } },
        y: { ticks: { color: "#8b9bb4", callback: (v) => v + "%" }, grid: { color: "rgba(34,44,60,0.5)" } },
      },
    },
  });

  if (researchWinRateChart) researchWinRateChart.destroy();
  researchWinRateChart = new Chart($("researchWinRateChart"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "2년 평균 승률(%)",
          data: strategies.map((s) => s.periods["2Y"][mkt].avg_win_rate_pct),
          backgroundColor: "rgba(255, 152, 0, 0.75)",
        },
        {
          label: "4년 평균 승률(%)",
          data: strategies.map((s) => s.periods["4Y"][mkt].avg_win_rate_pct),
          backgroundColor: "rgba(186, 104, 200, 0.78)",
        },
        {
          label: "6년 평균 승률(%)",
          data: strategies.map((s) => s.periods["6Y"][mkt].avg_win_rate_pct),
          backgroundColor: "rgba(38, 166, 154, 0.85)",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#c5d1e6" } } },
      scales: {
        x: { ticks: { color: "#b7c6de" }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: "#8b9bb4", callback: (v) => v + "%" }, grid: { color: "rgba(34,44,60,0.5)" } },
      },
    },
  });

  // Strategy summary table
  $("strategySummaryBody").innerHTML = strategies
    .map((s) => {
      const p2 = s.periods["2Y"][mkt];
      const p4 = s.periods["4Y"][mkt];
      const p6 = s.periods["6Y"][mkt];
      const avgScore = ((p2.score + p4.score + p6.score) / 3).toFixed(1);
      return `
        <tr>
          <td>
            <b>${s.id}. ${s.name}</b>
            <div class="muted">${s.description}</div>
          </td>
          <td class="num">${p2.avg_win_rate_pct}%</td>
          <td class="num ${pctClass(p2.avg_return_pct)}">${fmtPct(p2.avg_return_pct)}</td>
          <td class="num">${p4.avg_win_rate_pct}%</td>
          <td class="num ${pctClass(p4.avg_return_pct)}">${fmtPct(p4.avg_return_pct)}</td>
          <td class="num"><b>${p6.avg_win_rate_pct}%</b></td>
          <td class="num ${pctClass(p6.avg_return_pct)}"><b>${fmtPct(p6.avg_return_pct)}</b></td>
          <td class="num muted">${fmtPct(p6.avg_bnh_pct)}</td>
          <td class="num neg">${p6.avg_mdd_pct}%</td>
          <td class="num">${p6.avg_profit_factor}</td>
          <td class="num"><b>${avgScore}</b></td>
          <td><button class="btn btn-secondary btn-sm apply-row-btn" data-sid="${s.id}">적용</button></td>
        </tr>`;
    })
    .join("");

  $("strategySummaryBody").querySelectorAll(".apply-row-btn").forEach((b) => {
    b.addEventListener("click", () => applyStrategyToScanner(b.dataset.sid));
  });

  renderThemeSummary();
  renderAssetMatrix();
}

function renderThemeSummary() {
  if (!state.researchData) return;
  const sid = state.matrixStrategy;
  const strat = state.researchData.strategies.find((s) => s.id === sid) || state.researchData.strategies[0];
  if (!strat) return;
  const th2 = strat.periods["2Y"]?.THEMES || {};
  const th4 = strat.periods["4Y"]?.THEMES || {};
  const th6 = strat.periods["6Y"]?.THEMES || {};
  $("themeSummaryStrategyLabel").textContent = `${strat.id}. ${strat.name} 기준 (행 클릭 시 아래 종목표 필터)`;

  const rows = state.themes
    .map((th) => ({ th, p2: th2[th.id], p4: th4[th.id], p6: th6[th.id] }))
    .filter((r) => r.p6 && r.p6.count > 0)
    .sort((a, b) => b.p6.avg_return_pct - a.p6.avg_return_pct);

  $("themeSummaryBody").innerHTML = rows
    .map(
      ({ th, p2, p4, p6 }) => `
      <tr style="cursor:pointer" data-theme="${th.id}">
        <td><b>${th.label}</b></td>
        <td class="num muted">${p6.count}개</td>
        <td class="num">${p2.avg_win_rate_pct}%</td>
        <td class="num ${pctClass(p2.avg_return_pct)}">${fmtPct(p2.avg_return_pct)}</td>
        <td class="num">${p4.avg_win_rate_pct}%</td>
        <td class="num ${pctClass(p4.avg_return_pct)}">${fmtPct(p4.avg_return_pct)}</td>
        <td class="num"><b>${p6.avg_win_rate_pct}%</b></td>
        <td class="num ${pctClass(p6.avg_return_pct)}"><b>${fmtPct(p6.avg_return_pct)}</b></td>
        <td class="num muted">${fmtPct(p6.avg_bnh_pct)}</td>
        <td class="num neg">${p6.avg_mdd_pct}%</td>
        <td class="num"><b>${p6.avg_profit_factor}</b></td>
      </tr>`
    )
    .join("");

  $("themeSummaryBody").querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.matrixThemeFilter = tr.dataset.theme;
      $("matrixThemeFilter").value = tr.dataset.theme;
      renderAssetMatrix();
    });
  });
}

function renderAssetMatrix() {
  if (!state.researchData) return;
  const sid = state.matrixStrategy;
  const bucket = state.researchData.per_asset[sid];
  if (!bucket) return;

  const mkt = state.researchMarket;
  const thf = state.matrixThemeFilter;
  const rows = state.assets
    .filter((a) => (mkt === "ALL" || a.market === mkt) && (thf === "ALL" || a.theme === thf))
    .map((a) => ({
      asset: a,
      y2: bucket["2Y"]?.[a.symbol],
      y4: bucket["4Y"]?.[a.symbol],
      y6: bucket["6Y"]?.[a.symbol],
    }))
    .filter((r) => r.y6);

  const sortBy = $("matrixSortSelect").value;
  rows.sort((a, b) => {
    if (sortBy === "ret6y") return b.y6.total_return_pct - a.y6.total_return_pct;
    if (sortBy === "wr6y") return b.y6.win_rate_pct - a.y6.win_rate_pct;
    if (sortBy === "ret2y") return (b.y2?.total_return_pct ?? -999) - (a.y2?.total_return_pct ?? -999);
    if (sortBy === "mdd6y") return b.y6.mdd_pct - a.y6.mdd_pct;
    return a.asset.market.localeCompare(b.asset.market);
  });

  $("assetMatrixBody").innerHTML = rows
    .map(
      ({ asset, y2, y4, y6 }) => `
      <tr data-sym="${asset.symbol}">
        <td><b>${asset.name}</b> <span class="muted">${asset.symbol}</span></td>
        <td><span class="mkt-tag mkt-${asset.market}">${asset.market}</span><span class="theme-tag">${asset.theme || ""}</span></td>
        <td class="num">${y2 ? y2.win_rate_pct + "%" : "-"}</td>
        <td class="num ${y2 ? pctClass(y2.total_return_pct) : ""}">${y2 ? fmtPct(y2.total_return_pct) : "-"}</td>
        <td class="num">${y4 ? y4.win_rate_pct + "%" : "-"}</td>
        <td class="num ${y4 ? pctClass(y4.total_return_pct) : ""}">${y4 ? fmtPct(y4.total_return_pct) : "-"}</td>
        <td class="num"><b>${y6.win_rate_pct}%</b></td>
        <td class="num ${pctClass(y6.total_return_pct)}"><b>${fmtPct(y6.total_return_pct)}</b></td>
        <td class="num muted">${fmtPct(y6.bnh_return_pct)}</td>
        <td class="num neg">${y6.mdd_pct}%</td>
        <td class="num">${y6.total_signals}회</td>
      </tr>`
    )
    .join("");

  $("assetMatrixBody").querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => {
      jumpToChart(tr.dataset.sym, sid === "S6" ? state.chartStrategy : sid);
    });
  });
}

function jumpToChart(symbol, strategyId) {
  state.selectedSymbol = symbol;
  if (strategyId && strategyId !== "S6") {
    state.chartStrategy = strategyId;
    $("chartStrategySelect").value = strategyId;
  }
  document.querySelector('.tab-btn[data-tab="chart"]').click();
  renderAssetList();
  loadChart(symbol);
}

async function applyStrategyToScanner(sid) {
  if (sid === "S6") {
    showToast("S1~S5 전략을 기본 알림 전략으로 지정할 수 있습니다.");
    return;
  }
  state.scannerStrategy = sid;
  $("scannerStrategySelect").value = sid;
  if (!IS_STATIC && state.settings) {
    state.settings.active_strategy = sid;
    await apiFetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.settings),
    });
  }
  showToast(`전략 [${sid}]이(가) 신호 스캐너에 적용되었습니다!`);
  document.querySelector('.tab-btn[data-tab="scanner"]').click();
}

async function setGlobalExitRule(exitId, reloadChartNow = false, reloadResearchNow = false) {
  state.exitRule = exitId;
  ["chartExitSelect", "researchExitSelect", "scannerExitSelect"].forEach((id) => {
    if ($(id)) $(id).value = exitId;
  });
  if (reloadChartNow) await loadChart(state.selectedSymbol);
  if (reloadResearchNow) await loadResearch(false);
}

async function loadExitComparison() {
  const btn = $("runExitCompareBtn");
  if (btn) btn.disabled = true;
  try {
    if (IS_STATIC) {
      const validSid = ["S1", "S2", "S3", "S5"].includes(state.exitTestStrategy) ? state.exitTestStrategy : "S3";
      state.exitCompareData = await apiFetch(`./data/exits_${validSid}.json`);
    } else {
      const qs = new URLSearchParams({
        strategy_id: state.exitTestStrategy,
        short_window: state.shortWindow,
        long_window: state.longWindow,
        price_source: state.priceSource,
        scale_mode: state.scaleMode,
      });
      state.exitCompareData = await apiFetch(`/api/research/exits?${qs}`);
    }
    renderExitComparison();
  } catch (err) {
    showToast("청산 규칙 비교 오류: " + err.message, 4500);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function renderExitComparison() {
  if (!state.exitCompareData) return;
  const mkt = state.researchMarket;
  const bestId = state.exitCompareData.best_by_market?.[mkt]?.exit_id;
  $("exitCompareBody").innerHTML = state.exitCompareData.exits
    .map((ex) => {
      const p2 = ex.periods["2Y"][mkt];
      const p4 = ex.periods["4Y"][mkt];
      const p6 = ex.periods["6Y"][mkt];
      const badge = ex.id === bestId ? ` <span class="sig-badge sig-BUY">최적</span>` : "";
      return `
        <tr>
          <td>
            <b>${ex.name}</b>${badge}
            <div class="muted">${ex.description}</div>
          </td>
          <td class="num">${p2.avg_win_rate_pct}%</td>
          <td class="num ${pctClass(p2.avg_return_pct)}">${fmtPct(p2.avg_return_pct)}</td>
          <td class="num">${p4.avg_win_rate_pct}%</td>
          <td class="num ${pctClass(p4.avg_return_pct)}">${fmtPct(p4.avg_return_pct)}</td>
          <td class="num"><b>${p6.avg_win_rate_pct}%</b></td>
          <td class="num ${pctClass(p6.avg_return_pct)}"><b>${fmtPct(p6.avg_return_pct)}</b></td>
          <td class="num neg">${p6.avg_mdd_pct}%</td>
          <td class="num"><b>${p6.avg_profit_factor}</b></td>
          <td class="num muted">${p6.avg_hold_days}일</td>
          <td><button class="btn btn-secondary btn-sm apply-exit-btn" data-eid="${ex.id}">적용</button></td>
        </tr>`;
    })
    .join("");

  $("exitCompareBody").querySelectorAll(".apply-exit-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      await setGlobalExitRule(b.dataset.eid, false, true);
      showToast(`청산 규칙 [${b.dataset.eid}]이(가) 전체 대시보드에 적용되었습니다!`);
    });
  });
}

/* ==================== TAB 3: SIGNAL SCANNER & ALERTS ==================== */
async function loadScanner() {
  const btn = $("runScannerBtn");
  if (btn) btn.disabled = true;
  try {
    let data;
    if (IS_STATIC) {
      const validSid = ["AUTO_BEST", "S1", "S2", "S3", "S5"].includes(state.scannerStrategy)
        ? state.scannerStrategy
        : "AUTO_BEST";
      data = await apiFetch(`./data/scanner_${validSid}.json`);
      try {
        const rep = await apiFetch("./data/latest_report.json");
        $("dailyReportCard").classList.remove("hidden");
        $("dailyReportTitle").textContent = "📋 " + rep.title;
        $("dailyReportTime").textContent = rep.generated_at || "";
        $("dailyReportBody").textContent = rep.full_text || "";
      } catch (_) {}
    } else {
      const qs = new URLSearchParams({
        strategy_id: state.scannerStrategy,
        exit_rule: state.exitRule,
        short_window: state.shortWindow,
        long_window: state.longWindow,
        price_source: state.priceSource,
        scale_mode: state.scaleMode,
        near_threshold_pct: Number($("nearPctInput").value) || 3.0,
      });
      data = await apiFetch(`/api/scanner?${qs}`);
    }
    state.scannerData = data;
    state.scannerMap = {};
    (data.items || []).forEach((it) => {
      state.scannerMap[it.symbol] = it;
    });
    (data.indices || []).forEach((ix) => {
      state.scannerMap[ix.symbol] = ix;
    });
    if (data.rotation && data.rotation.markets) state.rotationData = data.rotation;
    renderTop30Board();
    renderRotationCard();
    renderPortfolioTab();
    renderScannerView();
    if (state.chartPayload) renderTradePlanCard();
  } catch (err) {
    showToast("스캐너 오류: " + err.message, 4500);
  } finally {
    if (btn) btn.disabled = false;
  }
}

function updateChartPortfolioButtons() {
  const sym = state.selectedSymbol;
  if ($("chartStarBtn")) {
    const starred = isStarred(sym);
    $("chartStarBtn").textContent = starred ? "★ 관심중" : "☆ 관심";
  }
  if ($("chartAddHoldingBtn")) {
    const h = getHolding(sym);
    $("chartAddHoldingBtn").textContent = h ? "💼 보유 수정" : "💼 보유 등록";
  }
}

function renderTradePlanCard() {
  const box = $("tradePlanGrid");
  if (!box || !state.chartPayload) return;
  const asset = state.chartPayload.asset;
  const it = state.scannerMap[asset.symbol];
  if (!it || !it.trade_plan) {
    box.innerHTML = `<div class="muted">매매 계획 데이터를 계산 중입니다...</div>`;
    return;
  }
  const tp = it.trade_plan;
  const cur = asset.currency;
  const cap = Number($("calcCapitalInput").value) || (cur === "KRW" ? 10000000 : 10000);
  const maxRiskPct = Number($("calcRiskPctInput").value) || 2.0;
  const maxLossBudget = cap * (maxRiskPct / 100);
  const riskPerUnit = Math.max(tp.entry_price - tp.stop_loss, tp.entry_price * 0.01);
  const rawQty = maxLossBudget / riskPerUnit;
  const recQty = cur === "KRW" ? Math.max(1, Math.floor(rawQty)) : Number(rawQty.toFixed(asset.market === "CRYPTO" ? 4 : 2));
  const recInvest = recQty * tp.entry_price;
  const expGain = recQty * (tp.target_1 - tp.entry_price);
  const disp = getDisplayRating(it);

  box.innerHTML = `
    <div class="tp-box">
      <div class="tp-label">현재가 · 의견</div>
      <div class="tp-val">${fmtPrice(tp.entry_price, cur)}</div>
      <div class="tp-sub"><span class="rate-badge ${disp.badgeClass}" style="font-size:10px;padding:1px 6px;">${disp.label}</span></div>
    </div>
    <div class="tp-box">
      <div class="tp-label">자동 손절가 (${tp.stop_basis})</div>
      <div class="tp-val neg">${fmtPrice(tp.stop_loss, cur)}</div>
      <div class="tp-sub">손절폭 -${tp.risk_pct}%</div>
    </div>
    <div class="tp-box">
      <div class="tp-label">1차 목표가 (${tp.t1_basis})</div>
      <div class="tp-val pos">${fmtPrice(tp.target_1, cur)}</div>
      <div class="tp-sub">예상 +${tp.upside_t1_pct}% · 2차 ${fmtPrice(tp.target_2, cur)}</div>
    </div>
    <div class="tp-box">
      <div class="tp-label">손익비 (R:R) · RSI</div>
      <div class="tp-val" style="color:#82b1ff">1 : ${tp.rr_ratio}</div>
      <div class="tp-sub">${renderRsiBadge(it)}</div>
    </div>
    <div class="tp-box">
      <div class="tp-label">권장 매수 수량 (손실 ${maxRiskPct}%)</div>
      <div class="tp-val">${recQty.toLocaleString()} ${asset.market === "CRYPTO" ? "개" : "주"}</div>
      <div class="tp-sub">투입금 약 ${fmtPrice(recInvest, cur)}</div>
    </div>
    <div class="tp-box">
      <div class="tp-label">1차 목표 시 예상 수익</div>
      <div class="tp-val pos">+${fmtPrice(expGain, cur)}</div>
      <div class="tp-sub">최대 손절 한도 -${fmtPrice(maxLossBudget, cur)}</div>
    </div>
  `;
}

function probBarColor(prob) {
  if (prob >= 75) return "linear-gradient(90deg, #ff9100, #ffea00)";
  if (prob >= 66) return "linear-gradient(90deg, #00c853, #69f0ae)";
  if (prob >= 56) return "#ffd54f";
  if (prob >= 42) return "#64748b";
  return "#ef5350";
}

function renderMarketThermometer(mr) {
  const grid = $("marketThermometerGrid");
  if (!grid || !mr) return;
  const all = mr.ALL || {};
  $("marketRegimeOverall").textContent = `전체 전체 종목 중 MA200 위 ${all.ma200_above_pct ?? 0}% · 💎 과매도 ${all.oversold_count ?? 0}종목`;

  const defs = [
    { key: "KOSPI", label: "🇰🇷 코스피 (70)" },
    { key: "KOSDAQ", label: "🚀 코스닥 (70)" },
    { key: "US", label: "🇺🇸 미국주식 (80)" },
    { key: "CRYPTO", label: "🪙 코인 (30)" },
  ];
  grid.innerHTML = defs
    .map((d) => {
      const m = mr[d.key] || { ma200_above_pct: 0, ma200_bull_pct: 0, oversold_count: 0, regime_label: "-" };
      const pct = m.ma200_above_pct || 0;
      const color = pct >= 55 ? "#00e676" : pct >= 30 ? "#ffd54f" : "#ef5350";
      return `
        <div class="thermo-card">
          <div class="thermo-head">
            <span>${d.label}</span>
            <span style="color:${color};font-size:11.5px;">${m.regime_label}</span>
          </div>
          <div class="thermo-bar"><div class="thermo-fill" style="width:${pct}%;background:${color}"></div></div>
          <div class="thermo-sub">
            <span>MA200 위 <b>${pct}%</b> (평평/상승 ${m.ma200_bull_pct}%)</span>
            <span style="color:#40e0ff">💎과매도 ${m.oversold_count}</span>
          </div>
        </div>`;
    })
    .join("");
}

function renderIndicesBoard(indices) {
  const idxGrid = $("indicesGrid");
  const macroGrid = $("macroGrid");
  if (!idxGrid || !macroGrid || !indices) return;

  const eqIdx = indices.filter((x) => x.group === "INDEX");
  const macros = indices.filter((x) => x.group === "MACRO");

  idxGrid.innerHTML = eqIdx
    .map((x) => {
      const arrow = x.ma200_state === "up" ? "↗" : x.ma200_state === "flat" ? "→" : "↘";
      const prob = Number(x.upside_prob || 0);
      const valStr = x.unit === "$" ? fmtPrice(x.close, "USD") : Number(x.close).toLocaleString("en-US", { maximumFractionDigits: 1 });
      return `
        <div class="idx-card" data-sym="${x.symbol}">
          <div class="idx-top">
            <span class="idx-name">${x.name}</span>
            <span class="idx-etf">${x.etf_tip}</span>
          </div>
          <div class="idx-price-row">
            <span class="idx-price">${valStr}</span>
            <span class="${pctClass(x.change_pct)}" style="font-size:11.5px;">${fmtPct(x.change_pct)}</span>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:4px;">
            <span class="rate-badge rate-${x.rating}" style="font-size:10px;padding:2px 6px;">${x.rating_label}</span>
            <b style="font-size:12px;color:${prob >= 66 ? "#69f0ae" : prob >= 55 ? "#ffd54f" : "#9db0cc"}">${prob.toFixed(0)}%</b>
          </div>
          <div class="idx-meta">
            <span>200${x.above_ma200 ? "▲" : "▼"}${arrow} · 1M <b class="${pctClass(x.ret20_pct)}">${fmtPct(x.ret20_pct)}</b></span>
          </div>
          <div class="idx-meta">
            <span>RSI ${x.rsi14 !== null ? (x.rsi14 <= 36 ? `<b style="color:#40e0ff">💎${x.rsi14}</b>` : x.rsi14) : "-"}</span>
            <span>${x.weekly_bull ? '<span class="pos">주봉↗</span>' : '<span class="neg">주봉↘</span>'}</span>
          </div>
        </div>`;
    })
    .join("");

  macroGrid.innerHTML = macros
    .map((m) => {
      const valStr =
        m.unit === "%" ? `${Number(m.close).toFixed(2)}%`
        : m.unit === "원" ? `${Math.round(m.close).toLocaleString("ko-KR")}원`
        : Number(m.close).toFixed(2);
      return `
        <div class="macro-card" data-sym="${m.symbol}">
          <div>
            <div style="font-weight:700;font-size:12.5px;">${m.name} <span class="muted">(${m.etf_tip})</span></div>
            <div class="muted" style="font-size:11px;">1개월 ${fmtPct(m.ret20_pct)} · RSI ${m.rsi14 ?? "-"}</div>
          </div>
          <div style="text-align:right;">
            <div style="font-size:15px;font-weight:800;">${valStr} <span class="${pctClass(m.change_pct)}" style="font-size:11px;">${fmtPct(m.change_pct)}</span></div>
            <span class="rate-badge rate-${m.status_code}" style="font-size:10px;padding:1px 7px;">${m.status_label}</span>
          </div>
        </div>`;
    })
    .join("");

  [...idxGrid.querySelectorAll(".idx-card"), ...macroGrid.querySelectorAll(".macro-card")].forEach((el) => {
    el.addEventListener("click", () => jumpToChart(el.dataset.sym, "S3"));
  });
}

function renderTop30Board() {
  const data = state.scannerData;
  if (!data || !data.items) return;

  renderIndicesBoard(data.indices);
  renderMarketThermometer(data.market_regime);

  const rc = data.rating_counts || {};
  const mySellAlerts = state.myHoldings.filter((h) => evaluateHoldingStatus(h, state.scannerMap[h.symbol]).alertLevel >= 2).length;
  $("top30RatingKpis").innerHTML = `
    <div class="kpi-box"><div><div class="muted">🔥 강력 매수</div><div class="muted">확률 75%↑ + PF≥1.2</div></div><div class="kpi-num" style="color:#ffab40">${rc.STRONG_BUY || 0}</div></div>
    <div class="kpi-box"><div><div class="muted">🟢 매수</div><div class="muted">확률 66~74%</div></div><div class="kpi-num pos">${rc.BUY || 0}</div></div>
    <div class="kpi-box"><div><div class="muted">🟡 매수 관심</div><div class="muted">확률 56~65%</div></div><div class="kpi-num" style="color:#ffd54f">${rc.WATCH_BUY || 0}</div></div>
    <div class="kpi-box"><div><div class="muted">💎 RSI 과매도</div><div class="muted">RSI ≤ 36 저점주목</div></div><div class="kpi-num" style="color:#40e0ff">${data.oversold_total || 0}</div></div>
    <div class="kpi-box" style="cursor:pointer" onclick="document.querySelector('.tab-btn[data-tab=portfolio]').click()"><div><div class="muted">💼 내 보유종목</div><div class="muted">매도경보 ${mySellAlerts}건</div></div><div class="kpi-num ${mySellAlerts > 0 ? "neg" : ""}" style="${mySellAlerts === 0 ? "color:#82b1ff" : ""}">${state.myHoldings.length}</div></div>
  `;

  $("top30UpdatedMeta").textContent = `기준: ${data.scanned_at}`;

  const ratingOrder = { STRONG_BUY: 4, BUY: 3, WATCH_BUY: 2, HOLD_WATCH: 1, SELL_WARN: 0 };
  const minRating = state.top30RatingFilter === "ALL" ? -1 : (ratingOrder[state.top30RatingFilter] ?? -1);

  const filtered = data.items
    .filter((it) => {
      if (state.top30MarketFilter !== "ALL" && it.market !== state.top30MarketFilter) return false;
      if (state.top30ThemeFilter !== "ALL" && it.theme !== state.top30ThemeFilter) return false;
      if ((ratingOrder[it.rating] ?? 0) < minRating) return false;
      if (state.top30OversoldOnly && (it.rsi14 === null || it.rsi14 > 36)) return false;
      if (state.top30RisingsOnly && !it.is_new_top30 && (it.prob_delta || 0) < 3 && (it.rank_delta || 0) < 3) return false;
      return true;
    })
    .sort((a, b) => (b.upside_prob - a.upside_prob) || (b.hist_pf_6y - a.hist_pf_6y) || (b.change_pct - a.change_pct))
    .slice(0, 30);

  if (filtered.length === 0) {
    $("top30TableBody").innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:28px;">선택한 필터 조건에 해당하는 종목이 없습니다.</td></tr>`;
    return;
  }

  $("top30TableBody").innerHTML = filtered
    .map((it, idx) => {
      const rank = idx + 1;
      const prob = Number(it.upside_prob || 0);
      const tp = it.trade_plan || {};
      const disp = getDisplayRating(it);
      const deltaBadge = it.is_new_top30
        ? `<span class="delta-new">NEW</span>`
        : it.rank_delta > 0
        ? `<span class="delta-up">▲${it.rank_delta}</span>`
        : it.rank_delta < 0
        ? `<span class="delta-down">▼${Math.abs(it.rank_delta)}</span>`
        : "";
      const probDeltaStr =
        it.prob_delta > 0.4
          ? `<div class="delta-up" style="margin:0">+${it.prob_delta.toFixed(1)}%p</div>`
          : it.prob_delta < -0.4
          ? `<div class="delta-down" style="margin:0">${it.prob_delta.toFixed(1)}%p</div>`
          : "";
      const factorsHtml = (it.prob_factors || [])
        .map((f) => `<span class="factor-chip">${f}</span>`)
        .join("");
      const star = isStarred(it.symbol);
      return `
        <tr data-sym="${it.symbol}">
          <td><button class="star-btn ${star ? "starred" : ""}" data-star="${it.symbol}">${star ? "★" : "☆"}</button></td>
          <td class="num">
            <span class="rank-num ${rank <= 3 ? "rank-top3" : ""}">${rank <= 3 ? ["🥇", "🥈", "🥉"][rank - 1] : rank}</span>${deltaBadge}
          </td>
          <td><b>${it.name}</b>${disp.isHeld ? `<span class="hold-tag">보유</span>` : ""} <div class="muted">${it.symbol}</div></td>
          <td><span class="mkt-tag mkt-${it.market}">${it.market}</span><span class="theme-tag">${it.theme || ""}</span></td>
          <td>
            <div class="prob-cell">
              <div class="prob-bar-track"><div class="prob-bar-fill" style="width:${prob}%;background:${probBarColor(prob)}"></div></div>
              <div style="text-align:right"><span class="prob-num" style="color:${prob >= 66 ? "#69f0ae" : prob >= 56 ? "#ffd54f" : prob < 42 ? "#ff8a80" : "#c5d1e6"}">${prob.toFixed(1)}%</span>${probDeltaStr}</div>
            </div>
          </td>
          <td><span class="rate-badge ${disp.badgeClass}">${disp.label}</span></td>
          <td class="num"><div>${fmtPrice(it.close, it.currency)}</div><div class="${pctClass(it.change_pct)}" style="font-size:11px;">${fmtPct(it.change_pct)}</div></td>
          <td style="font-size:11px;">
            <div><span class="neg">손절 ${fmtPrice(tp.stop_loss, it.currency)}</span> (-${tp.risk_pct}%)</div>
            <div><span class="pos">목표 ${fmtPrice(tp.target_1, it.currency)}</span> · <b>1:${tp.rr_ratio}</b></div>
          </td>
          <td>${renderRsiBadge(it)}</td>
          <td>${factorsHtml || `<span class="muted">${it.reason}</span>`}</td>
        </tr>`;
    })
    .join("");

  $("top30TableBody").querySelectorAll("button[data-star]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      toggleStar(btn.dataset.star);
    });
  });
  $("top30TableBody").querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => jumpToChart(tr.dataset.sym, "S3"));
  });
}

/* ==================== MY PORTFOLIO & WATCHLIST TAB ==================== */
function handleAddHolding() {
  const sym = $("pfSymbolSelect").value;
  const avgPrice = Number($("pfAvgPrice").value);
  const qty = Number($("pfQty").value);
  const buyDate = $("pfBuyDate").value || new Date().toISOString().slice(0, 10);
  const customStop = $("pfCustomStop").value ? Number($("pfCustomStop").value) : null;

  if (!sym || !(avgPrice > 0) || !(qty > 0)) {
    showToast("종목, 평균 매수가, 수량을 올바르게 입력해 주세요.");
    return;
  }
  const idx = state.myHoldings.findIndex((h) => h.symbol === sym);
  const entry = { symbol: sym, avgPrice, qty, buyDate, customStop };
  if (idx >= 0) {
    state.myHoldings[idx] = entry;
    showToast("보유종목 정보를 수정했습니다.");
  } else {
    state.myHoldings.push(entry);
    showToast("내 보유종목에 등록되었습니다!");
  }
  saveUserPortfolioStorage();
  $("pfAvgPrice").value = "";
  $("pfQty").value = "";
  $("pfCustomStop").value = "";
  updateChartPortfolioButtons();
  renderPortfolioTab();
  renderTop30Board();
  renderScannerView();
}

function removeHolding(sym) {
  state.myHoldings = state.myHoldings.filter((h) => h.symbol !== sym);
  saveUserPortfolioStorage();
  updateChartPortfolioButtons();
  renderPortfolioTab();
  renderTop30Board();
  renderScannerView();
  showToast("보유종목에서 삭제했습니다.");
}

async function exportPortfolioJson() {
  const blob = JSON.stringify({ holdings: state.myHoldings, watchlist: state.myWatchlist });
  try {
    await navigator.clipboard.writeText(blob);
    showToast("보유종목·관심종목 백업 데이터가 클립보드에 복사되었습니다!");
  } catch (_) {
    prompt("아래 백업 텍스트를 복사해 보관하세요:", blob);
  }
}

function importPortfolioJson() {
  const raw = prompt("복사해 둔 백업 JSON 텍스트를 붙여넣어 주세요:");
  if (!raw) return;
  try {
    const obj = JSON.parse(raw);
    if (Array.isArray(obj.holdings)) state.myHoldings = obj.holdings;
    if (Array.isArray(obj.watchlist)) state.myWatchlist = obj.watchlist;
    saveUserPortfolioStorage();
    renderPortfolioTab();
    renderTop30Board();
    renderScannerView();
    showToast("보유종목·관심종목 복원 완료!");
  } catch (err) {
    showToast("백업 데이터 형식이 올바르지 않습니다: " + err.message);
  }
}

function renderPortfolioTab() {
  const tbody = $("portfolioTableBody");
  const kpiWrap = $("portfolioKpis");
  const banner = $("portfolioAlertBanner");
  if (!tbody || !kpiWrap) return;

  let krCost = 0, krVal = 0, krDay = 0;
  let usCost = 0, usVal = 0, usDay = 0;
  const sellAlerts = [];
  const tpAlerts = [];

  const evalRows = state.myHoldings.map((h) => {
    const it = state.scannerMap[h.symbol];
    const asset = state.assets.find((a) => a.symbol === h.symbol) || { name: h.symbol, market: "", theme: "", currency: "USD" };
    const st = evaluateHoldingStatus(h, it);
    const cost = h.avgPrice * h.qty;
    const val = (it ? it.close : h.avgPrice) * h.qty;
    if (asset.currency === "KRW") {
      krCost += cost; krVal += val; krDay += st.dayAmt;
    } else {
      usCost += cost; usVal += val; usDay += st.dayAmt;
    }
    if (st.alertLevel >= 2) sellAlerts.push({ name: asset.name, label: st.label, detail: st.detail });
    if (st.alertLevel === 1) tpAlerts.push({ name: asset.name, label: st.label, detail: st.detail });
    return { h, it, asset, st, cost, val };
  });

  if (sellAlerts.length > 0 || tpAlerts.length > 0) {
    banner.classList.remove("hidden");
    const msgs = [
      ...sellAlerts.map((a) => `${a.label} · <b>${a.name}</b> (${a.detail})`),
      ...tpAlerts.map((a) => `${a.label} · <b>${a.name}</b> (${a.detail})`),
    ];
    banner.innerHTML = `🚨 <b>내 보유종목 점검 알림 (${msgs.length}건)</b>: ` + msgs.join(" &nbsp;|&nbsp; ");
  } else {
    banner.classList.add("hidden");
  }

  const krRet = krCost > 0 ? ((krVal / krCost) - 1) * 100 : 0;
  const usRet = usCost > 0 ? ((usVal / usCost) - 1) * 100 : 0;
  kpiWrap.innerHTML = `
    <div class="kpi-box"><div><div class="muted">🇰🇷 국내(KRW) 평가</div><div class="${pctClass(krVal - krCost)}">${fmtPrice(krVal - krCost, "KRW")} (${fmtPct(krRet)})</div></div><div class="kpi-num" style="font-size:18px;">${fmtPrice(krVal, "KRW")}</div></div>
    <div class="kpi-box"><div><div class="muted">🇺🇸·🪙 달러(USD) 평가</div><div class="${pctClass(usVal - usCost)}">${fmtPrice(usVal - usCost, "USD")} (${fmtPct(usRet)})</div></div><div class="kpi-num" style="font-size:18px;">${fmtPrice(usVal, "USD")}</div></div>
    <div class="kpi-box"><div><div class="muted">오늘 일일 변동</div><div class="muted">KRW / USD</div></div><div style="text-align:right;font-weight:700;"><div class="${pctClass(krDay)}">${krDay >= 0 ? "+" : ""}${fmtPrice(krDay, "KRW")}</div><div class="${pctClass(usDay)}">${usDay >= 0 ? "+" : ""}${fmtPrice(usDay, "USD")}</div></div></div>
    <div class="kpi-box"><div><div class="muted">🔴 매도·손절 경보</div><div class="muted">내 보유종목 기준</div></div><div class="kpi-num neg">${sellAlerts.length}</div></div>
    <div class="kpi-box"><div><div class="muted">🟣 익절검토 · 🟢 보유</div><div class="muted">총 ${state.myHoldings.length}종목</div></div><div class="kpi-num pos">${state.myHoldings.length - sellAlerts.length}</div></div>
  `;

  if (evalRows.length === 0) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:28px;">아직 등록된 보유종목이 없습니다. 위 폼에서 실제 보유 중인 종목의 매수가·수량을 입력하시면 수익률과 맞춤 매도/손절 경보가 자동 계산됩니다.</td></tr>`;
  } else {
    evalRows.sort((a, b) => b.st.alertLevel - a.st.alertLevel || b.st.pnlPct - a.st.pnlPct);
    tbody.innerHTML = evalRows
      .map(({ h, it, asset, st }) => {
        const cur = asset.currency;
        return `
          <tr data-sym="${h.symbol}">
            <td><b>${asset.name}</b><div class="muted">${h.symbol} · ${h.buyDate || ""}</div></td>
            <td><span class="mkt-tag mkt-${asset.market}">${asset.market}</span><span class="theme-tag">${asset.theme || ""}</span></td>
            <td class="num">${fmtPrice(h.avgPrice, cur)}</td>
            <td class="num"><div>${it ? fmtPrice(it.close, cur) : "-"}</div><div class="${it ? pctClass(it.change_pct) : ""}" style="font-size:11px;">${it ? fmtPct(it.change_pct) : "-"}</div></td>
            <td class="num">${Number(h.qty).toLocaleString()}</td>
            <td class="num"><div class="${pctClass(st.pnlPct)}" style="font-size:13px;">${fmtPct(st.pnlPct)}</div><div class="${pctClass(st.pnlAmt)}" style="font-size:11px;">${st.pnlAmt >= 0 ? "+" : ""}${fmtPrice(st.pnlAmt, cur)}</div></td>
            <td style="font-size:11px;"><div class="neg">손절 ${fmtPrice(st.stopLoss, cur)}</div><div class="pos">목표 ${fmtPrice(st.target1, cur)}</div></td>
            <td>${it ? renderRsiBadge(it) : "-"}</td>
            <td><span class="rate-badge ${st.badgeClass}">${st.label}</span><div class="muted" style="margin-top:2px;">${st.detail}</div></td>
            <td><button class="btn btn-secondary btn-sm del-hold-btn" data-del="${h.symbol}">삭제</button></td>
          </tr>`;
      })
      .join("");

    tbody.querySelectorAll("button[data-del]").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        removeHolding(b.dataset.del);
      });
    });
    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => jumpToChart(tr.dataset.sym, "S3"));
    });
  }

  // Watchlist table
  const wbody = $("watchlistTableBody");
  if (!wbody) return;
  if (state.myWatchlist.length === 0) {
    wbody.innerHTML = `<tr><td colspan="8" class="muted" style="text-align:center;padding:20px;">관심종목이 없습니다. TOP 30이나 차트에서 ☆ 별표를 눌러 추가해 보세요.</td></tr>`;
  } else {
    wbody.innerHTML = state.myWatchlist
      .map((sym) => {
        const it = state.scannerMap[sym];
        const asset = state.assets.find((a) => a.symbol === sym) || { name: sym, market: "", theme: "", currency: "USD" };
        if (!it) return "";
        const tp = it.trade_plan || {};
        const disp = getDisplayRating(it);
        return `
          <tr data-sym="${sym}">
            <td><b>${asset.name}</b> <span class="muted">${sym}</span></td>
            <td><span class="mkt-tag mkt-${asset.market}">${asset.market}</span><span class="theme-tag">${asset.theme || ""}</span></td>
            <td class="num"><b>${it.upside_prob.toFixed(1)}%</b></td>
            <td><span class="rate-badge ${disp.badgeClass}">${disp.label}</span></td>
            <td class="num">${fmtPrice(it.close, asset.currency)} <span class="${pctClass(it.change_pct)}">${fmtPct(it.change_pct)}</span></td>
            <td>${renderRsiBadge(it)}</td>
            <td style="font-size:11px;">손절 ${fmtPrice(tp.stop_loss, asset.currency)} / 목표 ${fmtPrice(tp.target_1, asset.currency)} (1:${tp.rr_ratio})</td>
            <td>
              <button class="btn btn-secondary btn-sm w-to-hold" data-sym="${sym}">+ 보유</button>
              <button class="btn btn-secondary btn-sm w-unstar" data-sym="${sym}">★ 해제</button>
            </td>
          </tr>`;
      })
      .join("");

    wbody.querySelectorAll(".w-to-hold").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        const it = state.scannerMap[b.dataset.sym];
        $("pfSymbolSelect").value = b.dataset.sym;
        if (it) $("pfAvgPrice").value = it.close;
        $("pfQty").focus();
      });
    });
    wbody.querySelectorAll(".w-unstar").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        toggleStar(b.dataset.sym);
      });
    });
    wbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => jumpToChart(tr.dataset.sym, "S3"));
    });
  }
}

function renderScannerView() {
  const data = state.scannerData;
  if (!data) return;

  const mySellCnt = state.myHoldings.filter((h) => evaluateHoldingStatus(h, state.scannerMap[h.symbol]).alertLevel >= 2).length;
  $("scannerKpis").innerHTML = `
    <div class="kpi-box"><div><div class="muted">🟢 신규 매수</div><div class="muted">${data.strategy_name}</div></div><div class="kpi-num pos">${data.counts.BUY}</div></div>
    <div class="kpi-box"><div><div class="muted">🟡 돌파 임박</div><div class="muted">추세선 ${$("nearPctInput").value}% 이내</div></div><div class="kpi-num" style="color:#ffd54f">${data.counts.NEAR}</div></div>
    <div class="kpi-box"><div><div class="muted">💎 RSI 과매도</div><div class="muted">RSI ≤ 36 매수 주목</div></div><div class="kpi-num" style="color:#40e0ff">${data.oversold_total || 0}</div></div>
    <div class="kpi-box"><div><div class="muted">💼 내 보유 매도경보</div><div class="muted">보유 ${state.myHoldings.length}종목 중</div></div><div class="kpi-num ${mySellCnt > 0 ? "neg" : ""}" style="${mySellCnt === 0 ? "color:#82b1ff" : ""}">${mySellCnt}</div></div>
  `;

  // Theme heat bar
  const themes = data.themes || [];
  $("scannerThemeBar").innerHTML = themes
    .map(
      (th) => `
      <div class="theme-heat-card ${state.scannerThemeFilter === th.id ? "active" : ""}" data-theme="${th.id}">
        <div class="theme-heat-name">${th.label}</div>
        <div class="theme-heat-meta">
          <span class="pos">매수 ${th.BUY}</span> ·
          <span style="color:#ffd54f">임박 ${th.NEAR}</span> ·
          <span style="color:#40e0ff">과매도 ${th.oversold || 0}</span><br/>
          MA200 강세 <b>${th.ma200_ok_pct}%</b> (${th.total}종목)
        </div>
      </div>`
    )
    .join("");

  $("scannerThemeBar").querySelectorAll(".theme-heat-card").forEach((el) => {
    el.addEventListener("click", () => {
      state.scannerThemeFilter = state.scannerThemeFilter === el.dataset.theme ? "ALL" : el.dataset.theme;
      $("scannerThemeFilter").value = state.scannerThemeFilter;
      renderScannerView();
    });
  });

  const filteredItems = data.items.filter((it) => {
    if (state.scannerThemeFilter !== "ALL" && it.theme !== state.scannerThemeFilter) return false;
    if (state.scannerOversoldOnly && (it.rsi14 === null || it.rsi14 > 36)) return false;
    return true;
  });

  $("scannerTableBody").innerHTML = filteredItems
    .map((it) => {
      const h = getHolding(it.symbol);
      const disp = getDisplayRating(it);
      // Status column reflects user's own holdings for HOLD/SELL, and clean buy/near/oversold/watch for unowned stocks
      let statusHtml = `<span class="sig-badge sig-WATCH">⚪ 관망</span>`;
      if (h) {
        const st = evaluateHoldingStatus(h, it);
        statusHtml = st.alertLevel >= 2
          ? `<span class="sig-badge sig-SELL">🔴 보유매도</span>`
          : `<span class="sig-badge sig-HOLD">💼 보유중</span>`;
      } else if (it.signal === "BUY") {
        statusHtml = `<span class="sig-badge sig-BUY">🟢 신규매수</span>`;
      } else if (it.signal === "NEAR") {
        statusHtml = `<span class="sig-badge sig-NEAR">🟡 돌파임박</span>`;
      } else if (it.rsi14 !== null && it.rsi14 <= 36) {
        statusHtml = `<span class="rsi-oversold">💎 과매도</span>`;
      }
      return `
      <tr data-sym="${it.symbol}">
        <td>${statusHtml}</td>
        <td><span class="rate-badge ${disp.badgeClass}">${disp.label}</span></td>
        <td class="num"><b>${Number(it.upside_prob || 0).toFixed(1)}%</b></td>
        <td><b>${it.name}</b> <span class="muted">${it.symbol}</span></td>
        <td><span class="mkt-tag mkt-${it.market}">${it.market}</span><span class="theme-tag">${it.theme || ""}</span></td>
        <td class="num">${fmtPrice(it.close, it.currency)}</td>
        <td class="num ${pctClass(it.change_pct)}">${fmtPct(it.change_pct)}</td>
        <td>
          <span class="${it.above_ma20 ? "pos" : "neg"}">20${it.above_ma20 ? "▲" : "▼"}</span> ·
          <span class="${it.above_ma200 ? "pos" : "neg"}">200${it.above_ma200 ? "▲" : "▼"}</span> ·
          ${renderRsiBadge(it)}
        </td>
        <td class="num ${it.dist_short_upper_pct !== null && it.dist_short_upper_pct <= 0 ? "pos" : "muted"}">
          ${it.dist_short_upper_pct !== null ? fmtPct(it.dist_short_upper_pct) : "-"}
        </td>
        <td class="num ${it.dist_long_upper_pct !== null && it.dist_long_upper_pct <= 0 ? "pos" : "muted"}">
          ${it.dist_long_upper_pct !== null ? fmtPct(it.dist_long_upper_pct) : "-"}
        </td>
        <td class="muted">${h ? evaluateHoldingStatus(h, it).detail : it.reason}</td>
      </tr>`;
    })
    .join("");

  $("scannerTableBody").querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => jumpToChart(tr.dataset.sym, state.scannerStrategy === "AUTO_BEST" ? "S3" : state.scannerStrategy));
  });
}

async function saveUserSettings() {
  const payload = {
    short_window: state.shortWindow,
    long_window: state.longWindow,
    price_source: state.priceSource,
    scale_mode: state.scaleMode,
    fee_rate: 0.001,
    near_threshold_pct: Number($("nearPctInput").value) || 3.0,
    active_strategy: state.scannerStrategy,
    exit_rule: state.exitRule,
    alerts: {
      macos_enabled: $("cfgMacos").checked,
      notify_near_breakout: $("cfgNotifyNear").checked,
      telegram_enabled: $("cfgTelegram").checked,
      telegram_bot_token: $("cfgTgToken").value.trim(),
      telegram_chat_id: $("cfgTgChatId").value.trim(),
      discord_enabled: $("cfgDiscord").checked,
      discord_webhook_url: $("cfgDiscordUrl").value.trim(),
    },
  };
  try {
    state.settings = await apiFetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    $("alertFeedback").textContent = "✓ 알림 및 전략 설정이 저장되었습니다.";
    showToast("설정 저장 완료!");
  } catch (err) {
    $("alertFeedback").textContent = "저장 실패: " + err.message;
  }
}

async function testAlert() {
  await saveUserSettings();
  try {
    const res = await apiFetch("/api/alerts/test", { method: "POST" });
    const summary = (res.results || [])
      .map((r) => `${r.channel}: ${r.ok ? "성공" : "실패(" + r.error + ")"}`)
      .join(" / ");
    $("alertFeedback").textContent = summary || "활성화된 알림 채널이 없습니다.";
    showToast("테스트 알림 발송 완료: " + summary);
  } catch (err) {
    $("alertFeedback").textContent = "테스트 실패: " + err.message;
  }
}

async function sendAlertsNow() {
  const btn = $("sendAlertsNowBtn");
  btn.disabled = true;
  try {
    const res = await apiFetch(`/api/alerts/send?strategy_id=${state.scannerStrategy}`, { method: "POST" });
    if (!res.notified) {
      showToast(res.message || "발송할 신호가 없습니다.");
    } else {
      const okCnt = (res.alert_results || []).filter((r) => r.ok).length;
      showToast(`신호 ${res.triggered_count}건 알림 발송 완료 (${okCnt}개 채널 성공)`);
    }
  } catch (err) {
    showToast("알림 발송 오류: " + err.message, 4500);
  } finally {
    btn.disabled = false;
  }
}

init();


/* ==================== PAPER ROTATION PORTFOLIO ==================== */
function renderRotationCard() {
  const grid = $("rotationGrid");
  if (!grid) return;
  const rot = state.rotationData;
  if (!rot || !rot.markets || Object.keys(rot.markets).length === 0) {
    grid.innerHTML = `<div class="muted">${rot && rot.error ? "순환 포트폴리오 계산 오류: " + escHtml(rot.error) : "시장별 최적(AUTO_BEST) 스캔에서 표시됩니다."}</div>`;
    return;
  }
  const labels = { KOSPI: "🇰🇷 코스피", KOSDAQ: "🚀 코스닥", US: "🇺🇸 미국", CRYPTO: "🪙 코인" };
  const pct = (v, d = 0) => `<span class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : ""}${Number(v).toFixed(d)}%</span>`;
  $("rotationMeta").textContent = `${rot.start}부터 재생 · 규칙은 2026-11-26 고정 (이후 성과가 진짜 검증)`;
  grid.innerHTML = Object.entries(rot.markets)
    .map(([mkt, m]) => {
      const ps = m.perf_since_start, bs = m.bnh_since_start, py = m.perf_ytd, by = m.bnh_ytd;
      const buys = m.orders_next_open.buy.map((x) => escHtml(x.name)).join(", ") || "없음";
      const sells = m.orders_next_open.sell.map((x) => escHtml(x.name)).join(", ") || "없음";
      const holds = m.holdings.length
        ? m.holdings
            .map(
              (h) => `<div data-sym="${escHtml(h.symbol)}" title="${escHtml(h.entry_date)} 진입 @ ${fmtPrice(h.entry_price, h.currency)}"><span>${h.sell_next_open ? "🔻 " : ""}${escHtml(h.name)}</span><span>${pct(h.return_pct, 1)} · ${h.weight_pct.toFixed(0)}%</span></div>`
            )
            .join("")
        : `<div class="muted">보유 없음 (현금 ${m.cash_pct.toFixed(0)}%)</div>`;
      return `
        <div class="rot-box">
          <div class="rot-head"><span>${labels[mkt] || mkt}</span><span class="rot-badge ${m.regime_on ? "on" : "off"}">지수필터 ${m.regime_on ? "켜짐 · 투자" : "꺼짐 · 현금화"}</span></div>
          <div class="muted" title="${escHtml(m.basis)}">${escHtml(m.label)} · ${m.slots}칸</div>
          <div class="rot-perf">
            <div class="muted">누적</div><div>${pct(ps.ret)} <span class="muted">(보유 ${pct(bs.ret)})</span></div>
            <div class="muted">올해</div><div>${pct(py.ret, 1)} <span class="muted">(보유 ${pct(by.ret, 1)})</span></div>
            <div class="muted">최대낙폭</div><div>${pct(ps.mdd)} <span class="muted">(보유 ${pct(bs.mdd)})</span></div>
            <div class="muted">기준일</div><div>${escHtml(m.as_of)}</div>
          </div>
          <div class="rot-orders">▶ <b>다음 시가 매수</b>: ${buys}<br>▶ <b>다음 시가 매도</b>: ${sells}</div>
          <div class="muted">보유 ${m.holdings.length}/${m.slots} · 현금 ${m.cash_pct.toFixed(0)}%</div>
          <div class="rot-hold">${holds}</div>
        </div>`;
    })
    .join("");
  grid.querySelectorAll(".rot-hold div[data-sym]").forEach((el) => {
    el.addEventListener("click", () => jumpToChart(el.dataset.sym, "S3"));
  });
  renderRotationCompare(rot.compare, labels, pct);
}

function renderRotationCompare(cmp, labels, pct) {
  const body = $("rotationCompareBody");
  if (!body) return;
  if (!cmp || !cmp.markets) {
    body.innerHTML = `<tr><td colspan="8" class="muted">비교 데이터가 없습니다.</td></tr>`;
    return;
  }
  $("rotationCompareMeta").textContent = `규칙 고정일 ${cmp.freeze_date}`;
  $("rotationCompareLegend").innerHTML = (cmp.candidates || [])
    .map((c) => `<b>${escHtml(c.label)}</b>: ${escHtml(c.desc)}`)
    .join(" &nbsp;|&nbsp; ");
  const cell = (p, d = 1) => (p ? pct(p.ret, d) : `<span class="muted">시작 전</span>`);
  const rows = [];
  Object.entries(cmp.markets).forEach(([mkt, m]) => {
    const best = Math.max(...m.rows.map((r) => (r.since_freeze ? r.since_freeze.ret : -1e9)));
    m.rows.forEach((r, i) => {
      const orders = [
        r.buy_next_open.length ? `매수 ${r.buy_next_open.map(escHtml).join(", ")}` : "",
        r.sell_next_open.length ? `매도 ${r.sell_next_open.map(escHtml).join(", ")}` : "",
      ].filter(Boolean).join(" / ") || `<span class="muted">없음</span>`;
      const star = r.since_freeze && r.since_freeze.ret === best && m.rows.filter((x) => x.since_freeze).length > 1 ? " 🏆" : "";
      rows.push(`<tr>
        ${i === 0 ? `<td rowspan="${m.rows.length + 1}"><b>${labels[mkt] || mkt}</b><div class="muted">${m.slots}칸 · ${escHtml(m.as_of)}</div></td>` : ""}
        <td title="${escHtml(r.rule)}">${escHtml(r.label)}${star}</td>
        <td>${cell(r.since_freeze)} <span class="muted">${r.forward_days ? r.forward_days + "일" : ""}</span></td>
        <td>${pct(r.ytd.ret, 1)}</td><td>${pct(r.since_start.ret)}</td><td>${pct(r.since_start.mdd)}</td>
        <td>${r.holdings}/${m.slots}</td><td style="max-width:280px">${orders}</td></tr>`);
    });
    rows.push(`<tr class="muted"><td>단순보유</td><td>${cell(m.bnh.since_freeze)}</td><td>${pct(m.bnh.ytd.ret, 1)}</td><td>${pct(m.bnh.since_start.ret)}</td><td>${pct(m.bnh.since_start.mdd)}</td><td>-</td><td>-</td></tr>`);
  });
  body.innerHTML = rows.join("");
}

function escHtml(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}


/* ==================== 화면 한국어 표시 (보이는 글자만 변환, 코드·데이터 키는 그대로) ==================== */
const KO_TERMS = [
  [/Buy\s*&\s*Hold/g, "단순보유"], [/B&H/g, "단순보유"],
  [/(^|[^A-Za-z0-9])MA200(?![0-9])/g, "$1200일선"], [/(^|[^A-Za-z0-9])MA50(?![0-9])/g, "$150일선"],
  [/(^|[^A-Za-z0-9])MA40(?![0-9])/g, "$140일선"], [/(^|[^A-Za-z0-9])MA20(?![0-9])/g, "$120일선"],
  [/(^|[^A-Za-z0-9])MA5(?![0-9])/g, "$15일선"], [/(^|[^A-Za-z])MDD(?![A-Za-z])/g, "$1최대낙폭"],
  [/R:R/g, "손익비"], [/(^|[^A-Za-z])(?:TOP|Top)\s*(\d+)/g, "$1상위 $2"], [/(^|[^A-Za-z])TOP(?![A-Za-z])/g, "$1상위"],
  [/(^|[^A-Za-z])PF(?![A-Za-z])/g, "$1이익계수"], [/(^|[^A-Za-z])NEW(?![A-Za-z])/g, "$1신규"],
  [/(^|[^A-Za-z])Sharpe(?![A-Za-z])/g, "$1샤프"], [/(^|[^A-Za-z])CAGR(?![A-Za-z])/g, "$1연복리"],
  [/TrendLine Quant Lab/g, "추세선 퀀트 연구소"],
];
function koText(t) {
  let out = t;
  for (const [rx, rep] of KO_TERMS) out = out.replace(rx, rep);
  return out;
}
function koTranslateNode(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, {
    acceptNode: (n) => (n.parentNode && /^(SCRIPT|STYLE|TEXTAREA)$/.test(n.parentNode.nodeName) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  });
  let n;
  while ((n = walker.nextNode())) {
    const v = n.nodeValue;
    if (/[A-Za-z]/.test(v)) {
      const k = koText(v);
      if (k !== v) n.nodeValue = k;
    }
  }
  root.querySelectorAll && root.querySelectorAll("[title],[placeholder]").forEach((el) => {
    ["title", "placeholder"].forEach((a) => {
      const v = el.getAttribute(a);
      if (v && /[A-Za-z]/.test(v)) {
        const k = koText(v);
        if (k !== v) el.setAttribute(a, k);
      }
    });
  });
}
document.addEventListener("DOMContentLoaded", () => {
  document.title = koText(document.title);
  koTranslateNode(document.body);
  new MutationObserver((muts) => {
    for (const m of muts) {
      if (m.type === "characterData") {
        const v = m.target.nodeValue, k = koText(v);
        if (k !== v) m.target.nodeValue = k;
      } else m.addedNodes.forEach((nd) => (nd.nodeType === 3 ? (nd.nodeValue = koText(nd.nodeValue)) : nd.nodeType === 1 && koTranslateNode(nd)));
    }
  }).observe(document.body, { childList: true, subtree: true, characterData: true });
});

// ==================== 선물 탭 (깃허브 액션이 매시간 futures-data 브랜치에 올린 자료) ====================
const fut = { data: null, sel: "NQ", iv: "60m", days: 30, charts: {}, long: {}, chart: null, timer: null, lastTime: 0 };

function futDataBase() {
  let owner = "smartjd824", repo = "trendline-lab";
  const host = location.hostname;
  if (host.endsWith(".github.io")) {
    owner = host.split(".")[0];
    const p = location.pathname.split("/").filter(Boolean);
    if (p.length) repo = p[0];
  }
  return `https://raw.githubusercontent.com/${owner}/${repo}/futures-data/futures`;
}

async function futFetch(name) {
  const res = await fetch(`${futDataBase()}/${name}?t=${Date.now()}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`${name} ${res.status}`);
  return res.json();
}

async function loadFutures(force = false) {
  try {
    const before = fut.data && fut.data.updated_kst;
    if (force || !fut.data) fut.data = await futFetch("latest.json");
    if (force && fut.data.updated_kst !== before) { fut.charts = {}; fut.long = {}; }   // 새 자료가 있을 때만 다시 받음
    if (force || !fut.cross) fut.cross = await fetch(`${futDataBase().replace("futures-data/futures", "main/track")}/cross_paper.json?t=${Date.now()}`, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).catch(() => null);
    renderFutHeader();
    renderFutCards();
    renderFutExtras();
    await renderFutDetail();
  } catch (err) {
    console.error(err);
    $("futUpdated").textContent = "선물 자료를 아직 불러올 수 없습니다 (첫 자동 실행 전이거나 네트워크 문제)";
  }
  futSetupTimer();
}

function futSetupTimer() {
  clearInterval(fut.timer);
  if ($("futAutoRefresh") && $("futAutoRefresh").checked) {
    fut.timer = setInterval(() => {
      const busy = draw.tool || draw.sel || draw.pop || draw.drag;      // 선을 고치거나 글씨를 쓰는 중에는 새로 그리지 않음
      if ($("tab-futures").classList.contains("active") && !busy) loadFutures(true);
    }, 5 * 60 * 1000);
  }
}

function renderFutHeader() {
  const d = fut.data;
  $("futUpdated").textContent = `자료 갱신 ${d.updated_kst} (한국 시간, 매시간 7분 전후)`;
  const n = d.night || {};
  $("futNightLabel").textContent = n.label || "-";
  $("futNightLabel").className = "fut-night-label " + (n.mode === "quiet" ? "on" : "off");
  const bot = d.bot_username;
  const link = (cmd) => (bot ? `https://t.me/${bot}?start=${cmd}` : "#");
  $("futNightTonight").href = link("night_tonight");
  $("futNightOn").href = link("night_on");
  $("futNightOff").href = link("night_off");
  ["futNightTonight", "futNightOn", "futNightOff"].forEach((id) => {
    $(id).classList.toggle("disabled", !bot);
    $(id).title = bot ? "텔레그램이 열리면 시작(Start)을 누르세요" : "봇 정보를 아직 받지 못했습니다";
  });
  const r = d.rule || {};
  $("futRules").innerHTML = `
    <div>🟢 <b>매수</b>: ${escHtml(r.buy || "")}</div>
    <div>⛔ <b>손절</b>: ${escHtml(r.stop || "")}</div>
    <div>🟡 <b>매도</b>: ${escHtml(r.sell_half || "")}</div>
    <div>🟡 <b>매도</b>: ${escHtml(r.sell_all || "")}</div>
    <div class="muted">연구 근거: 1시간봉 약 2년 4개월 + 일봉 약 8년 검증, 비용(미끄러짐·수수료) 반영. 과거 성적이 미래를 보장하지 않습니다.</div>`;
}

function futStateText(it) {
  const st = it.state || {};
  if (st.status === "매수 신호") return `<span class="fut-badge buy">🟢 매수 신호</span>`;
  if (st.status === "없음") return `<span class="fut-badge flat">관망</span>`;
  return `<span class="fut-badge hold">💼 ${escHtml(st.status)}</span>`;
}

function renderFutCards() {
  const items = fut.data.items || [];
  $("futCards").innerHTML = items
    .map((it) => {
      const st = it.state || {};
      const pnl = st.r_now != null ? `<div class="fut-pnl ${st.r_now >= 0 ? "pos" : "neg"}">${st.r_now >= 0 ? "+" : ""}${st.r_now}R</div>` : "";
      return `
      <div class="card fut-card ${it.code === fut.sel ? "active" : ""}" data-code="${it.code}">
        <div class="fut-card-top"><span class="fut-name">${it.icon} ${escHtml(it.name)}</span><span class="muted">${it.code} · ${it.micro}</span></div>
        <div class="fut-price">${Number(it.price).toLocaleString()} <span class="${it.day_chg_pct >= 0 ? "pos" : "neg"}">${it.day_chg_pct >= 0 ? "+" : ""}${it.day_chg_pct}%</span></div>
        <div class="fut-card-bottom">${futStateText(it)}${pnl}</div>
        <div class="muted">${it.live_partial ? "진행 중 봉 " : "봉 "}${it.time_kst} · 매도: ${escHtml(it.exit_rule)}</div>
      </div>`;
    })
    .join("");
  $("futCards").querySelectorAll(".fut-card").forEach((el) =>
    el.addEventListener("click", () => {
      fut.sel = el.dataset.code;
      renderFutCards();
      renderFutDetail();
    })
  );
}

// ---- 실전 기록 · 경제지표 · 계산기 · 내 포지션 ----
function renderFutExtras() {
  const d = fut.data;
  const lv = d.live || {};
  $("futLiveSince").textContent = lv.since ? `${lv.since}부터` : "";
  const rows = (d.items || []).map((it) => {
    const l = it.live || {};
    return `<tr><td>${it.icon} ${escHtml(it.name)}</td><td class="num">${l.n || 0}회</td><td class="num">${l.win != null ? l.win + "%" : "-"}</td><td class="num ${l.avg_r >= 0 ? "pos" : "neg"}">${l.avg_r != null ? (l.avg_r >= 0 ? "+" : "") + l.avg_r + "R" : "-"}</td><td class="num ${l.micro_total >= 0 ? "pos" : "neg"}">$${Number(l.micro_total || 0).toLocaleString()}</td><td>${escHtml(it.state.status === "없음" ? "관망" : it.state.status)}</td></tr>`;
  }).join("");
  $("futLiveBox").innerHTML = `
    <div class="fut-bt">끝난 거래 <b>${lv.n || 0}회</b> · 마이크로 합계 <b class="${lv.micro_total >= 0 ? "pos" : "neg"}">$${Number(lv.micro_total || 0).toLocaleString()}</b>${lv.win != null ? ` · 승률 ${lv.win}%` : ""}</div>
    <table class="data-table"><thead><tr><th>종목</th><th class="num">거래</th><th class="num">승률</th><th class="num">평균</th><th class="num">마이크로 $</th><th>지금</th></tr></thead><tbody>${rows}</tbody></table>
    <div class="muted">과거 성적이 아니라 운영을 시작한 뒤 실제로 나온 신호만 셉니다. 금·나스닥은 2계약(반반) 기준.</div>` + futPaperHtml(d.paper, "기울기 전략") + futPaperHtml(d.paper_ladder, "🪜 사다리 전략 (금)") + futPaperHtml(d.paper_reclaim, "🔄 120선 회복 전략 (3종목)") + futPaperHtml(d.paper_short, "🔻 숏 전략 (시험 · 크루드 일봉 · 금 1시간봉)", -1) + futPaperHtml(d.paper_breakout, "📈 일봉 돌파 전략 (나스닥 · 금)") + futPaperHtml(d.paper_reversal, "🔁 초기 반전 전략 (나스닥 · 금)") + futPaperHtml(d.paper_dip, "🎯 눌림 반등 전략 (나스닥)") + futPaperHtml(d.paper_tl_hour, "📐 추세선 돌파 (1시간봉)") + futPaperHtml(d.paper_tl_day, "📐 일봉 추세선 돌파") + goldLineHtml(d.gold_line) + oilDailyHtml(d.oil_daily) + crossPaperHtml(fut.cross) + trend4hHtml(d.trend4h) + line3Html(d.line3) + coinTlHtml(d.coins) + coinTlHtml(d.coins_ma, "📊 <b>코인 정배열 전략 (비트코인 · 리플 · 4시간봉)</b> — 이동평균 5>60>40 → 5>40>60 정배열 + 200선 위 + MACD 0선·시그널 위 매수 · BTC 일봉 50일선 위면 사다리 10→30→60선(손절 4ATR), 아래면 +2ATR에서 1/3 이익 실현 후 본전 손절(처음 3ATR) · 최대 40일 (2019~2022 검증: 비트코인 +814% · 리플 +224%)") + stockTlHtml(d.stocks, d.stock_summary) + kosdaqHtml(d.kosdaq, d.kosdaq_summary);

  const cal = d.calendar || [];
  const nowS = Date.now() / 1000;
  $("futCalBox").innerHTML = cal.length
    ? `<table class="data-table"><tbody>${cal.map((c) => `<tr class="${c.ts < nowS ? "muted" : ""}"><td>${c.time_kst}</td><td>${escHtml(c.ko)}</td><td>${c.impact === "High" ? "🔴 중요" : "🟠"}</td></tr>`).join("")}</tbody></table>`
    : `<div class="muted">이번 주 남은 주요 지표가 없습니다. 새 주 일정은 일요일에 올라옵니다.</div>`;
  renderFutCalc();
  renderFutPositions();
}

function usdSigned(v) {
  const r = Math.round(Number(v) || 0);
  return `${r > 0 ? "+" : r < 0 ? "-" : "±"}$${Math.abs(r).toLocaleString()}`;
}

function goldLineHtml(g) {
  if (!g) return "";
  const pct = (v) => { const n = Number(v) || 0; return `<b class="${n >= 0 ? "pos" : "neg"}">${n > 0 ? "+" : n < 0 ? "-" : "±"}${Math.abs(n).toFixed(2)}%</b>`; };
  const side = (s) => (s > 0 ? "🔼 매수" : "🔽 숏");
  const p = g.pos;
  const now = p ? `지금 ${side(p.side)} ${Number(p.entry).toLocaleString()} (${escHtml(p.entry_kst)})${p.pnl_pct != null ? ` · ${pct(p.pnl_pct)}` : ""} · 청산 예정 ${escHtml(p.due_kst)}` : "지금 쉬는 중";
  const rows = (g.trades || []).map((t) => `<tr><td>${side(t.side)}</td><td class="muted">${escHtml(t.entry_kst)} → ${escHtml(t.exit_kst)}</td><td class="num">${Number(t.entry).toLocaleString()} → ${Number(t.exit).toLocaleString()}</td><td class="muted">${escHtml(t.why)}</td><td class="num">${pct(t.ret_pct)}</td></tr>`).join("");
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">🥇 <b>금 노란선 돌파 (1시간봉 · 양방향 · ${g.rest ? "😴 큰 흐름 하락이라 텔레그램은 쉬고 기록만" : "텔레그램 알림"})</b> — 3번 이상 닿은 노란선 위로 마감하면 매수, 아래로 마감하면 숏 · 24시간 뒤 청산(반대 신호면 더 일찍) · 비용 반영</div>
    <div class="muted">${escHtml(g.since)}부터 ${g.n}건 · 이김 ${g.win} · 누적 ${pct(g.total_pct)} · 최근 7일 ${pct(g.week_pct)} &nbsp;|&nbsp; ${now}</div>
    ${rows ? `<table class="data-table"><thead><tr><th>방향</th><th>들어감 → 나옴</th><th class="num">가격</th><th>이유</th><th class="num">손익</th></tr></thead><tbody>${rows}</tbody></table>` : ""}</div>`;
}

function oilDailyHtml(o) {
  if (!o) return "";
  const pct = (v) => { const n = Number(v) || 0; return `<b class="${n >= 0 ? "pos" : "neg"}">${n > 0 ? "+" : n < 0 ? "-" : "±"}${Math.abs(n).toFixed(1)}%</b>`; };
  const n = o.now || {};
  const row = (k, name, rule, wait) => {
    const b = o[k] || {}, p = b.pos;
    const st = !p ? wait : p.day ? `보유 ${p.bars}거래일째 (${escHtml(p.day)}부터)${p.pnl_pct != null ? ` · ${pct(p.pnl_pct)}` : ""}` : `${escHtml(p.sig)} 신호 · 다음 종가에 들어감`;
    const tr = (b.trades || []).map((t) => `${escHtml(t.day)}→${escHtml(t.exit_day)} ${pct(t.ret_pct)}`).join(" · ");
    return `<tr><td>${name}</td><td class="muted">${rule}</td><td>${st}</td><td class="num">${b.n || 0}건 · 이김 ${b.win || 0} · ${pct(b.total_pct)}${tr ? `<div class="muted">${tr}</div>` : ""}</td></tr>`;
  };
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">🛢 <b>원유 일봉 (매수 = 텔레그램 알림 · 매도 = 참고 알림)</b> — 월물 교체가 반영된 원유 ETF(USO) 종가로 계산 · 비용 반영 · 손절 없음</div>
    <div class="muted">${escHtml(o.since)}부터 기록 · 마지막 확인 ${escHtml(o.last)} &nbsp;|&nbsp; 200일선 1달 ${pct(n.a)} · 2달 ${pct(n.b)}</div>
    <table class="data-table"><thead><tr><th></th><th>규칙과 41년 시험</th><th>지금</th><th class="num">기록</th></tr></thead><tbody>
    ${row("buy", "🔼 매수", "10일선이 40일선 위로 + 200일선 상승(또는 1달 -2%까지, 돌아서는 중) → 60거래일 · 54번 승률 70% · 1번당 +9.1%", `기다리는 중 · 200일선 조건 ${n.rise ? "맞음" : "안 맞음"} · 10일선이 40일선보다 ${pct(n.gap)}`)}
    ${row("sell", "🔽 매도 ⚠️ 참고", "20일선이 120일선 아래로 + 200일선 미세 하락 → 120일선 위 마감이면 정리 · 13번뿐 · 폭락 때만 크게 범", `기다리는 중 · 200일선 조건 ${n.fall ? "맞음" : "안 맞음"} · 20일선이 120일선보다 ${pct(n.gap2)}`)}
    </tbody></table></div>`;
}

function crossPaperHtml(b) {
  if (!b || !b.acc) return "";
  const pct = (v) => { const n = Number(v) || 0; return `<b class="${n >= 0 ? "pos" : "neg"}">${n > 0 ? "+" : n < 0 ? "-" : "±"}${Math.abs(n).toFixed(1)}%</b>`; };
  const row = (k, name, past) => {
    const a = b.acc[k], win = a.trades.filter((t) => t.ret > 0).length;
    const list = a.pos.map((q) => `${q.kind === "new" ? "🆕" : ""}${q.tl ? "📐" : ""} ${escHtml(q.name)} ${pct((q.up - 1) * 100)}`).join(" · ");
    return `<tr><td>${name}<div class="muted">과거 ${past}</div></td><td class="num">${pct((a.eq - 1) * 100)}</td><td class="num">${(a.mdd * 100).toFixed(1)}%</td><td class="num">${a.trades.length}건 · 이김 ${win}</td><td>${a.pos.length}/20칸${list ? `<div class="muted">${list}</div>` : ""}</td></tr>`;
  };
  const wait = (b.queue || []).length;
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">📒 <b>코스피 계좌 비교 (모의 · 텔레그램 알림 없음)</b> — 지금 알림에 15일선>50일선 돌파를 더하면 나아지는지 확인 · 비용 반영</div>
    <div class="muted">새 조건 🆕: 200일선 상승·평평 + 1년 고점의 90% 이상 + 60일 동안 급등 없음 + 하루 움직임 3% 이상 → 고점에서 20% 밀리면 매도 · 📐 = 고점을 이은 추세선을 20일 안에 돌파<br>${escHtml(b.since)}부터 기록 · 마지막 확인 ${escHtml(b.last)} · 나온 신호: 지금 알림 ${b.signals.old} · 새 조건 ${b.signals.new}${wait ? ` · 다음 날 시가에 살 후보 ${wait}` : ""}</div>
    <table class="data-table"><thead><tr><th>계좌 (20칸)</th><th class="num">누적</th><th class="num">최대 손실</th><th class="num">끝난 거래</th><th>보유</th></tr></thead><tbody>
    ${row("now", "지금 알림만", "연 +16.5% · 최대 손실 -36%")}
    ${row("mix", "지금 알림 10칸 + 새 조건 10칸", "연 +18.2% · 최대 손실 -32%")}
    </tbody></table></div>`;
}

function trend4hHtml(t) {
  if (!t || !(t.assets || []).length) return "";
  const pct = (v) => { const n = Number(v) || 0; return `<b class="${n >= 0 ? "pos" : "neg"}">${n > 0 ? "+" : n < 0 ? "-" : "±"}${Math.abs(n).toFixed(2)}%</b>`; };
  const rows = t.assets.map((a) => {
    const n = Number(a.size_pct) || 0;
    const side = n > 0 ? `🔼 롱 ${n.toFixed(1)}%` : n < 0 ? `🔽 숏 ${Math.abs(n).toFixed(1)}%` : "쉼 (롱·숏 반반)";
    return `<tr><td>${a.icon} ${escHtml(a.name)}<div class="muted">${Number(a.price).toLocaleString()}</div></td><td>${side}</td><td class="muted">롱 ${a.up} · 숏 ${a.down}</td><td class="num">${a.flips}번</td><td class="num">${pct(a.pnl_pct)}</td></tr>`;
  }).join("");
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">🧭 <b>금 + 코인 4시간봉 양방향 (모의 기록 · 알림 없음)</b> — 4시간봉 종가가 평균선(30·60·120·300개)보다 1 ATR 위면 롱, 아래면 숏, 반대 신호까지 유지 · 금 50% + 코인 5개 50% · 비용 반영</div>
    <div class="muted">${escHtml(t.since)}부터 누적 ${pct(t.total_pct)} · 최근 7일 ${pct(t.week_pct)} · 가장 크게 준 때 ${pct(t.dd_pct)} &nbsp;|&nbsp; 지난 시험(2021~26): 연 +12.3% · 가장 크게 준 때 -9.2% (앞으로도 같다는 뜻은 아님)</div>
    <table class="data-table"><thead><tr><th>종목</th><th>지금 (전체 원금 대비)</th><th>빠르기 4개 방향</th><th class="num">방향 바꿈</th><th class="num">누적</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function line3Html(t) {
  if (!t || !(t.rows || []).length) return "";
  const pct = (v) => { const n = Number(v) || 0; return `<b class="${n >= 0 ? "pos" : "neg"}">${n > 0 ? "+" : n < 0 ? "-" : "±"}${Math.abs(n).toFixed(2)}%</b>`; };
  const mark = (v) => (v > 0 ? "🔼" : v < 0 ? "🔽" : "·");
  const rows = t.rows.map((a) => {
    const st = a.out ? "올해 상위 12개에서 빠짐" : a.warm ? "새로 상장 · 선이 쌓이는 중" : a.since_kst ? `💼 보유 ${Number(a.size_pct).toFixed(1)}%<div class="muted">${escHtml(a.since_kst)}부터 · 가격 ${pct(a.move_pct)}</div>` : "쉼";
    return `<tr><td>${a.icon} ${escHtml(a.name)}<div class="muted">${Number(a.price).toLocaleString(undefined, { maximumSignificantDigits: 6 })}</div></td><td>${st}</td><td>${(a.dirs || []).map(mark).join(" ")}</td><td class="num">${pct(a.pnl_pct)}<div class="muted">사고판 ${a.n}번</div></td></tr>`;
  }).join("");
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">📐 <b>금 + 코인 추세선 3개 다수결 매수 (모의 기록 · 알림 없음)</b> — 짧은 선(100봉)·중간 선(300봉)·긴 선(600봉) 중 2개 이상이 고점선을 위로 뚫은 상태면 보유, 아니면 쉼 · 금 50% + 거래대금 상위 코인 12개 50% (해마다 다시 뽑음 · 지금은 ${escHtml(t.year)}년 목록) · 비용 반영</div>
    <div class="muted">${escHtml(t.since)}부터 누적 ${pct(t.total_pct)} (금 ${pct(t.gold_pct)} · 코인 ${pct(t.coin_pct)}) · 최근 7일 ${pct(t.week_pct)} · 가장 크게 준 때 ${pct(t.dd_pct)} &nbsp;|&nbsp; 지난 시험(2022~26, 금 이월비용 약 1% 빼기 전): 연 +13.6% · 가장 크게 준 때 -11% · 코인은 2025~26년에 거의 본전 (앞으로도 같다는 뜻은 아님)</div>
    <table class="data-table"><thead><tr><th>종목</th><th>지금 (전체 원금 대비)</th><th>짧은·중간·긴 선</th><th class="num">누적</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function coinTlHtml(cs, title) {
  if (!cs || !cs.length) return "";
  const rows = cs.map((c) => {
    if (c.error) return `<tr><td>${c.icon} ${escHtml(c.name)}</td><td colspan="4" class="muted">자료 오류</td></tr>`;
    const s = c.state || {}, lv = c.live || {}, b = c.backtest || {};
    const st = s.status === "보유" ? `${s.star ? "⭐ " : ""}💼 보유 · ${escHtml(s.entry_kst)} ${Number(s.entry).toLocaleString()} · 매도선 ${escHtml(s.stage)} ${s.line != null ? Number(s.line).toLocaleString() : "-"} · <b class="${s.pnl_pct >= 0 ? "pos" : "neg"}">${s.pnl_pct >= 0 ? "+" : ""}${s.pnl_pct}%</b>`
      : s.status === "매수 신호" ? `🟢 매수 신호 — 다음 봉 시가` : `관망${s.note ? ` · ${escHtml(s.note)}` : ` · 노란 선 ${s.line != null ? Number(s.line).toLocaleString() : "없음"}${s.line != null ? ` (닿음 ${s.touches}번 · 지금 ${s.dist_pct >= 0 ? "+" : ""}${s.dist_pct}%)` : ""}`}${s.above200 != null ? ` · 200선 ${s.above200 ? "위 ✅" : "아래"} · MACD ${s.macd_ok ? "✅" : "아님"} · BTC ${s.btc_up ? "상승장(사다리)" : "하락장(1/3 이익 실현)"}` : ""}`;
    const ev = (c.recent_events || [])[0];
    return `<tr><td>${c.icon} ${escHtml(c.name)}<div class="muted">${Number(c.price).toLocaleString()}</div></td><td>${st}</td>
      <td class="muted">${ev ? `${ev.star ? "⭐ " : ""}${escHtml(ev.bar_kst)} ${escHtml(ev.kind)}` : "-"}</td>
      <td class="num">${lv.n || 0}건 · <b class="${(lv.ret_sum || 0) >= 0 ? "pos" : "neg"}">${(lv.ret_sum || 0) >= 0 ? "+" : ""}${lv.ret_sum || 0}%</b></td>
      <td class="muted">최근 ${b.since || ""}~ ${b.n || 0}회 · 합 ${b.ret_sum >= 0 ? "+" : ""}${b.ret_sum ?? 0}%${b.star_n ? ` (⭐ ${b.star_n}회 · 합 ${b.star_ret_sum >= 0 ? "+" : ""}${b.star_ret_sum}%)` : ""}</td></tr>`;
  }).join("");
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">${title || `🪙 <b>코인 노란 선 전략 (체인링크 · 1시간봉)</b> — 노란 선(3번+) 돌파 + 200선 위 + MACD 0선·시그널 위 매수 · BTC 일봉 50일선 위면 사다리 10→30→60선(손절 4ATR), 아래면 +2ATR에서 1/3 이익 실현 후 본전 손절(처음 3ATR) · 최대 10일 (수수료 한쪽 0.1% 반영)`}</div>
    <table class="data-table"><thead><tr><th>코인</th><th>지금</th><th>최근 신호</th><th>운영 시작 뒤</th><th>최근 기록</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

function stockTlHtml(ss, sum) {
  if (!ss || !ss.length) return "";
  const ok = ss.filter((x) => !x.error);
  const pct = (v) => `<b class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}%</b>`;
  const active = ok.filter((x) => x.state && x.state.status !== "없음").map((x) => {
    const s = x.state;
    const st = s.status === "보유" ? `💼 보유 · ${escHtml(s.entry_kst)} ${Number(s.entry).toLocaleString()} · 매도선 ${escHtml(s.stage)} ${s.line != null ? Number(s.line).toLocaleString() : "-"} · ${pct(s.pnl_pct)}` : "🟢 매수 신호 — 다음 봉 시가";
    return `<tr><td>${s.star2 ? "⭐⭐ " : s.star ? "⭐ " : ""}${x.icon} ${escHtml(x.name)}</td><td>${st}</td></tr>`;
  }).join("");
  const near = ok.filter((x) => x.state && x.state.status === "없음" && x.state.line != null && x.state.dist_pct > -3 && x.state.dist_pct <= 0 && x.state.touches >= 3)
    .map((x) => `${x.icon} ${escHtml(x.name)} (선까지 ${Math.abs(x.state.dist_pct)}%${x.state.regime_up ? "" : " · 큰 흐름 하락"}${x.state.aligned ? "" : " · 정배열 아님"})`).join(" · ");
  const evs = ok.flatMap((x) => (x.recent_events || []).map((e) => ({ ...e, nm: `${x.icon} ${x.name}` }))).sort((a, b) => b.ts - a.ts).slice(0, 8)
    .map((e) => `<tr><td>${e.star2 ? "⭐⭐ " : e.star ? "⭐ " : ""}${escHtml(e.nm)}</td><td class="muted">${escHtml(e.bar_kst)}</td><td>${escHtml(e.kind)}</td><td class="num">${Number(e.price).toLocaleString()}</td></tr>`).join("");
  const bt = (sum && sum.bt) || {};
  const bs = (sum && sum.bt_star) || null;
  const bs2 = (sum && sum.bt_star2) || null;
  const starTxt = (bs && bs.n ? ` · ⭐ 강한 돌파 ${bs.n}회 · 이김 ${bs.win} · 1회 평균 ${pct(bs.ret_sum / bs.n)}` : "") +
    (bs2 && bs2.n ? ` · ⭐⭐ 강한 돌파+시장 ${bs2.n}회 · 이김 ${bs2.win} · 1회 평균 ${pct(bs2.ret_sum / bs2.n)}` : "");
  const liveStar = sum && sum.star_n ? ` (⭐ ${sum.star_n}건 · 합 ${pct(sum.star_ret_sum)})` : "";
  const btTxt = ["US", "KR"].map((m) => bt[m] ? `${m === "US" ? "🇺🇸 미국" : "🇰🇷 코스피"} ${bt[m].n}회 · 이김 ${bt[m].win} · 1회 평균 ${pct(bt[m].n ? bt[m].ret_sum / bt[m].n : 0)}` : "").join(" / ");
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">📈📐 <b>주식 노란 선 전략 (1시간봉 · 미국 29 · 코스피 29 + KODEX 200)</b> — 고점 3번+ 닿은 노란 하락선 돌파 + 일봉 큰 흐름 상승 + 정배열(5>25>75) 매수 · 사다리 10→30→60선 매도 · 비상 손절 4ATR (텔레그램은 코스피 ⭐만 · 나머지는 기록만)</div>
    <div class="muted">운영 시작(${escHtml((sum && sum.since) || "")}) 뒤 ${sum ? sum.n : 0}건 · 이김 ${sum ? sum.win : 0} · 합 ${pct(sum ? sum.ret_sum : 0)}${liveStar} &nbsp;|&nbsp; 지난 1년 기록: ${btTxt}${starTxt}${ok.length < ss.length ? ` · 시세 실패 ${ss.length - ok.length}종목` : ""}</div>
    ${active ? `<table class="data-table"><thead><tr><th>종목</th><th>지금</th></tr></thead><tbody>${active}</tbody></table>` : `<div class="muted">지금 보유·매수 신호 종목 없음 (조건이 까다로워 1주일에 1~2번 정도)</div>`}
    ${near ? `<div class="muted">노란 선 바로 아래(3% 안, 3번+ 닿음): ${near}</div>` : ""}
    ${evs ? `<table class="data-table"><thead><tr><th>최근 신호</th><th>봉</th><th>종류</th><th>가격</th></tr></thead><tbody>${evs}</tbody></table>` : ""}</div>`;
}

function kosdaqHtml(ks, sum) {
  if (!ks || !ks.length) return "";
  const ok = ks.filter((x) => !x.error);
  const pct = (v) => `<b class="${v >= 0 ? "pos" : "neg"}">${v >= 0 ? "+" : ""}${Number(v).toFixed(1)}%</b>`;
  const active = ok.filter((x) => x.state && x.state.status !== "없음").map((x) => {
    const s = x.state;
    const st = s.status === "보유" ? `💼 보유 · ${escHtml(s.entry_kst)} ${Number(s.entry).toLocaleString()} · 매도선 ${escHtml(s.stage)} ${s.line != null ? Number(s.line).toLocaleString() : "-"} · ${pct(s.pnl_pct)}` : "🟢 매수 신호 — 다음 날 시가";
    return `<tr><td>🚀 ${escHtml(x.name)}</td><td>강한 돌파 · ${st}</td></tr>`;
  }).join("") + ok.filter((x) => x.ahn_state && x.ahn_state.status !== "없음").map((x) => {
    const s = x.ahn_state;
    const st = s.status === "보유" ? `💼 보유 · ${escHtml(s.entry_kst)} ${Number(s.entry).toLocaleString()} · ${pct(s.pnl_pct)}` : "🟡 매수 신호 — 다음 날 시가";
    return `<tr><td>${s.star ? "⭐ " : ""}🚀 ${escHtml(x.name)}</td><td>안랩형 · ${st}</td></tr>`;
  }).join("");
  const near = ok.filter((x) => x.state && x.state.status === "없음" && x.state.line != null && x.state.dist_pct > -3 && x.state.dist_pct <= 0 && x.state.touches >= 2 && x.state.regime_up)
    .map((x) => `${escHtml(x.name)} (선까지 ${Math.abs(x.state.dist_pct)}%)`).join(" · ");
  const evs = ok.flatMap((x) => (x.recent_events || []).map((e) => ({ ...e, nm: x.name }))).sort((a, b) => b.ts - a.ts).slice(0, 8)
    .map((e) => `<tr><td>${e.star ? "⭐ " : ""}🚀 ${escHtml(e.nm)}</td><td class="muted">${escHtml(e.bar_kst)}</td><td>${escHtml(e.kind)}</td><td class="num">${Number(e.price).toLocaleString()}</td></tr>`).join("");
  const bt = (sum && sum.bt) || {};
  const ba = (sum && sum.bt_ahn) || {};
  return `<div class="fut-paper"><div class="fut-bt" style="margin-top:12px">🚀 <b>코스닥 강한 돌파 (일봉 · 코스닥 ${ok.length}종목)</b> — 노란 선(2번+) 돌파 + 큰 흐름 상승(50>200) + 거래량 3배 매수 · 사다리 10→30→60일선 매도 · 비상 손절 4ATR (참고 알림)<br>🚀 <b>안랩형 (참고)</b> — 큰 흐름 상관없이 20일 최고가 + 이평선 모임(4% 안) + 거래량 3배 + 고가 마감 + 1년 고점 30% 안 · 노란 선도 넘으면 ⭐</div>
    <div class="muted">운영 시작(${escHtml((sum && sum.since) || "")}) 뒤 강한 돌파 ${sum ? sum.n : 0}건 · 합 ${pct(sum ? sum.ret_sum : 0)} · 안랩형 ${sum ? sum.ahn_n || 0 : 0}건 · 합 ${pct(sum ? sum.ahn_ret_sum || 0 : 0)} &nbsp;|&nbsp; 지난 1년: 강한 돌파 ${bt.n || 0}회 · 이김 ${bt.win || 0} · 1회 ${pct(bt.n ? bt.ret_sum / bt.n : 0)} · 안랩형 ${ba.n || 0}회 · 이김 ${ba.win || 0} · 1회 ${pct(ba.n ? ba.ret_sum / ba.n : 0)}${ok.length < ks.length ? ` · 시세 실패 ${ks.length - ok.length}종목` : ""}</div>
    ${active ? `<table class="data-table"><thead><tr><th>종목</th><th>지금</th></tr></thead><tbody>${active}</tbody></table>` : `<div class="muted">지금 보유·매수 신호 종목 없음</div>`}
    ${near ? `<div class="muted">노란 선 바로 아래(3% 안 · 큰 흐름 상승): ${near} — 거래량 3배로 넘으면 신호</div>` : ""}
    ${evs ? `<table class="data-table"><thead><tr><th>최근 신호</th><th>봉</th><th>종류</th><th>가격</th></tr></thead><tbody>${evs}</tbody></table>` : ""}</div>`;
}

function futPaperHtml(pp, label = "", sgn = 1) {
  if (!pp) return "";
  const names = Object.fromEntries((fut.data.items || []).map((x) => [x.code, x]));
  const openRows = Object.entries(pp.open || {}).map(([code, o]) => {
    const it = names[code];
    if (!it) return "";
    const usd = sgn * (it.price - o.entry) / it.tick * it.micro_tick_value * o.units;
    return `<tr><td>${it.icon} ${escHtml(it.name)}</td><td>${sgn < 0 ? "숏 " : ""}보유 ${o.units}계약</td><td>${o.entry_kst} @ ${Number(o.entry).toLocaleString()}</td><td class="num ${usd >= 0 ? "pos" : "neg"}">${usdSigned(usd)}</td></tr>`;
  }).join("");
  const closedRows = (pp.closed || []).slice(0, 10).map((c) =>
    `<tr><td>${c.icon} ${escHtml(c.name)}</td><td>${escHtml(c.kind)} ${c.qty}계약</td><td>${c.entry_kst} ${Number(c.entry).toLocaleString()} → ${c.exit_kst} ${Number(c.exit).toLocaleString()}</td><td class="num ${c.usd >= 0 ? "pos" : "neg"}">${usdSigned(c.usd)}</td></tr>`).join("");
  return `
    <div class="fut-paper">
      <div class="fut-bt" style="margin-top:12px">📒 <b>가상 매매 · ${escHtml(label)}</b> (알림 받고 10분 뒤 체결 가정 · 마이크로) — 확정 <b>${pp.n}건</b> · 누적 <b class="${pp.total_usd >= 0 ? "pos" : "neg"}">${usdSigned(pp.total_usd)}</b>${pp.n ? ` · 이익 ${pp.wins}건` : ""}${pp.queued ? ` · 체결 대기 ${pp.queued}건` : ""}</div>
      ${openRows || closedRows ? `<table class="data-table"><tbody>${openRows}${closedRows}</tbody></table>` : `<div class="muted">아직 가상 매매가 없습니다. 다음 매수 신호부터 기록됩니다.</div>`}
    </div>`;
}

function renderFutCalc() {
  if (!fut.data) return;
  const cap = Number($("futCalcCap").value) || 0;
  const pct = Number($("futCalcRisk").value) || 1;
  const budget = cap * pct / 100;
  $("futCalcBox").innerHTML = `<div class="muted">1회 허용 손실 $${budget.toLocaleString()}</div>` + (fut.data.items || []).map((it) => {
    const m = Math.floor(budget / it.risk_micro);
    const sd = Math.floor(budget / it.risk_std);
    const need = it.exit_mode === "half" ? " (반반 매도는 2계약 이상 필요)" : "";
    return `<div class="fut-calc-row">${it.icon} <b>${escHtml(it.name)}</b> · 1계약 위험 마이크로 $${it.risk_micro} / 표준 $${it.risk_std}<br>→ <b class="${m >= 1 ? "pos" : "neg"}">마이크로 ${m}계약</b>${sd >= 1 ? ` · 표준 ${sd}계약` : ""}${m >= 1 && m < 2 ? need : ""}${m < 1 ? " — 금액이 부족해 손절 위험이 허용 손실보다 큽니다" : ""}</div>`;
  }).join("");
}

const FUT_POS_KEY = "fut_positions_v1";
function futLoadPos() { try { return JSON.parse(localStorage.getItem(FUT_POS_KEY) || "{}"); } catch { return {}; } }
function futSavePos(p) { localStorage.setItem(FUT_POS_KEY, JSON.stringify(p)); }

function futTgLink(cmd) {
  const bot = fut.data && fut.data.bot_username;
  return bot ? `https://t.me/${bot}?start=${cmd}` : "#";
}

function renderFutPositions() {
  const pos = futLoadPos();
  const items = Object.fromEntries((fut.data?.items || []).map((x) => [x.code, x]));
  const codes = Object.keys(pos);
  $("futPosList").innerHTML = codes.length ? codes.map((code) => {
    const p = pos[code], it = items[code];
    if (!it) return "";
    const tv = p.size === "micro" ? it.micro_tick_value : it.tick_value;
    const pnl = (it.price - p.entry) / it.tick * tv * p.qty;
    const risk = p.stop ? (p.entry - p.stop) / it.tick * tv * p.qty : null;
    const fmtP = (v) => String(v).replace(".", "p");
    const startCmd = `pos_${code}_${fmtP(p.entry)}_${p.qty}_${p.size}${p.stop ? "_" + fmtP(p.stop) : ""}`.slice(0, 64);
    const hitStop = p.stop && it.price <= p.stop;
    return `<div class="fut-pos-row">
      <span>${it.icon} <b>${code === "NQ" ? (p.size === "micro" ? "MNQ" : "NQ") : code === "GC" ? (p.size === "micro" ? "MGC" : "GC") : (p.size === "micro" ? "MCL" : "CL")}</b> ${p.qty}계약 @ ${Number(p.entry).toLocaleString()}</span>
      <span>현재 ${Number(it.price).toLocaleString()} → <b class="${pnl >= 0 ? "pos" : "neg"}">${pnl >= 0 ? "+" : ""}$${Math.round(pnl).toLocaleString()}</b></span>
      <span>${p.stop ? `내 손절 ${Number(p.stop).toLocaleString()} (위험 $${Math.round(risk).toLocaleString()})${hitStop ? " ⛔ 도달" : ""}` : "내 손절 없음"}</span>
      <span>규칙 상태: ${escHtml(it.state.status === "없음" ? "관망" : it.state.status)}</span>
      <a class="btn btn-secondary btn-sm" href="${futTgLink(startCmd)}" target="_blank" rel="noopener">📨 알림에 등록</a>
      <a class="btn btn-secondary btn-sm" href="${futTgLink(`pos_${code}_close`)}" target="_blank" rel="noopener" data-del="${code}">🗑 삭제</a>
    </div>`;
  }).join("") : `<div class="muted">등록된 포지션이 없습니다.</div>`;
  $("futPosList").querySelectorAll("[data-del]").forEach((a) => a.addEventListener("click", () => {
    const p2 = futLoadPos(); delete p2[a.dataset.del]; futSavePos(p2); setTimeout(renderFutPositions, 50);
  }));
}

const FUT_IV = { "60m": "1시간봉", "15m": "15분봉", "5m": "5분봉" };

// 긴 기간 파일(열별 숫자 목록) → 차트 자료. 이동평균선은 여기서 계산
function futUnpack(x) {
  const candles = x.t.map((time, i) => ({ time, open: x.o[i], high: x.h[i], low: x.l[i], close: x.c[i] }));
  const ma = (n) => {
    const out = [];
    let sum = 0;
    for (let i = 0; i < x.c.length; i++) {
      sum += x.c[i];
      if (i >= n) sum -= x.c[i - n];
      if (i >= n - 1) out.push({ time: x.t[i], value: sum / n });
    }
    return out;
  };
  return { candles, ma20: ma(20), ma60: ma(60), ma200: ma(200), trendlines: x.trendlines, markers: x.markers };
}

// 최근 자료로 충분하면 그대로, 긴 기간이나 5분봉이면 긴 파일을 받아서 그림
async function futShowChart(it) {
  const code = it.code, iv = fut.iv, span = (it.chart_days || {})[iv];
  const label = `${it.icon} ${it.name} (${it.symbol}) · ${FUT_IV[iv]}`;
  $("futIntervalGroup").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.iv === iv));
  $("futRangeGroup").querySelectorAll(".seg-btn").forEach((x) => {
    const d = Number(x.dataset.days);
    x.disabled = !!(d && span && d > span + 7);
    x.title = x.disabled ? `${FUT_IV[iv]} 자료는 지금 약 ${span}일치입니다 (매시간 쌓이는 중)` : "";
    x.classList.toggle("active", d === fut.days);
  });
  const short = fut.charts[code][iv];
  const cs = short ? short.candles : [];
  const have = cs.length ? (cs[cs.length - 1].time - cs[0].time) / 86400 : 0;
  const key = `${code}_${iv}`;
  let cd = short, note = "";
  if (!short || !fut.days || fut.days > have) {
    if (!fut.long[key]) {
      $("futChartTitle").textContent = `${label} · 긴 기간 불러오는 중…`;
      let got = null;
      try { got = futUnpack(await futFetch(`long_${key}.json`)); } catch (e) { console.warn(e); }
      if (got) fut.long[key] = got;
      if (fut.sel !== code || fut.iv !== iv) return;      // 받는 사이 다른 차트를 고름
    }
    if (fut.long[key]) cd = fut.long[key];
    else note = short ? " · 긴 기간 자료를 받지 못해 최근만 표시" : " · 자료 준비 중 (다음 매시간 갱신 뒤 표시)";
  }
  $("futChartTitle").textContent = label + note;
  drawFutChart(cd || { candles: [] });
}

async function renderFutDetail() {
  const it = (fut.data.items || []).find((x) => x.code === fut.sel) || (fut.data.items || [])[0];
  if (!it) return;
  fut.sel = it.code;
  $("futSymGroup").querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("active", x.dataset.code === it.code));
  if (!fut.charts[it.code]) fut.charts[it.code] = await futFetch(`chart_${it.code}.json`);
  await futShowChart(it);

  const st = it.state || {};
  const rows = [];
  const rg = it.regime || {};
  if (rg.up != null) {
    rows.push(`<div class="fut-ladder"><b>큰 흐름 (일봉 50일선 · 200일선)</b>: ${rg.up ? `<b class="pos">📈 상승</b> — 롱 전략 그대로` : `<b class="neg">⏸ 하락</b> — 신규 매수는 쉬거나 작게 (숏은 25년 시험에서 효과 없음)`}`
      + ` · ${escHtml(rg.since || "")}부터 · 50일선 ${Number(rg.ma50).toLocaleString()} vs 200일선 ${Number(rg.ma200).toLocaleString()} (${rg.gap_pct >= 0 ? "+" : ""}${rg.gap_pct}%)</div>`);
  }
  rows.push(`<div class="fut-state-main">${futStateText(it)}</div>`);
  if (st.entry != null) {
    rows.push(`<div>진입 ${st.entry_kst} · <b>${Number(st.entry).toLocaleString()}</b> · 손절 <b class="neg">${Number(st.stop).toLocaleString()}</b></div>`);
    rows.push(`<div>지금 손익 <b class="${st.r_now >= 0 ? "pos" : "neg"}">${st.r_now >= 0 ? "+" : ""}${st.r_now}R</b> (마이크로 약 $${st.micro_now})</div>`);
  }
  if (st.status === "매수 신호") rows.push(`<div>다음 봉 시가에 매수 · 기준가 ${st.ref} · 손절 ${st.stop}</div>` + (st.pullback ? `<div>💡 눌림 매수 참고가 <b>${st.pullback}</b> (기준가 − 0.25 ATR) · 2시간 안에 안 오면 시장가</div>` : ""));
  const s20 = st.s20;
  rows.push(`<div>20일선 기울기 <b class="${s20 >= 0 ? "pos" : "neg"}">${s20}</b> ${s20 >= 0 ? "(상승 중 — 0 아래로 꺾이면 " + (it.code === "CL" ? "전부" : "절반") + " 매도)" : "(하락 중 — 0 위로 바뀌고 조건이 맞으면 매수)"}</div>`);
  rows.push(`<div>200일선 대비 <b class="${st.dist200_pct >= 0 ? "pos" : "neg"}">${st.dist200_pct >= 0 ? "+" : ""}${st.dist200_pct}%</b> ${st.above200 ? "(위 — 매수 가능 구간)" : "(아래 — 매수 안 함 · 보유 중이면 나머지 매도)"} · RSI ${st.rsi}</div>`);
  rows.push(`<div class="muted">20일선 ${it.ma20} · 60일선 ${it.ma60} · 200일선 ${it.ma200} · 신호 판단 봉 ${st.signal_bar_kst}</div>`);
  if ((it.rolls || []).length) rows.push(`<div class="muted">🔁 월물 교체 보정: ${it.rolls.map((r) => `${r.time_kst} ${r.spread > 0 ? "+" : ""}${r.spread}${r.method === "estimate" ? "(추정)" : ""}`).join(", ")}</div>`);
  for (const [key, title] of [["ladder", "🪜 사다리 전략"], ["reclaim", "🔄 120선 회복 전략"], ["short", "🔻 숏 전략 (시험)"], ["breakout", "📈 일봉 돌파 전략"], ["reversal", "🔁 초기 반전 전략"], ["dip", "🎯 눌림 반등 전략"], ["majortl", "📐 주요 추세선 (노란 선)"], ["tl_hour", "📐⭐ 추세선 돌파 전략 (1시간봉)"], ["tl_day", "📐 일봉 추세선 돌파"], ["bigtrend", "🌊 큰 추세 알림 (참고)"]]) {
    if (!it[key]) continue;
    const L = it[key], ls = L.state || {}, lb = L.backtest || {}, lv = L.live || {};
    let st = "";
    if (ls.status === "보유") st = `💼 보유 · 진입 ${ls.entry_kst} ${Number(ls.entry).toLocaleString()} · 매도 기준선 <b>${escHtml(ls.stage)}</b> ${Number(ls.line).toLocaleString()} · 비상 손절 ${Number(ls.stop).toLocaleString()} · 지금 <b class="${ls.r_now >= 0 ? "pos" : "neg"}">${ls.r_now >= 0 ? "+" : ""}${ls.r_now}R</b>`;
    else if (ls.status === "매수 신호") st = `🟢 매수 신호 — 다음 봉 시가 매수 (기준가 ${ls.ref})`;
    else st = key === "ladder" ? `관망 · 준비 상태 ${ls.setup_recent ? "있음" : "없음"}${ls.gap_atr != null ? ` · 20선과 40선 간격 ${ls.gap_atr} ATR` : ""}` : "관망 · 120선 회복 신호 기다리는 중";
    if (key === "breakout" && ls.status === "없음") st = `관망 · 직전 20일 최고가 ${ls.high20 != null ? Number(ls.high20).toLocaleString() : "-"}${ls.dist_pct != null ? ` (지금 ${ls.dist_pct >= 0 ? "+" : ""}${ls.dist_pct}%)` : ""} — 위로 마감하면 매수`;
    if (key === "reversal" && ls.status === "없음") st = `관망 · 180일 상방 추세선 ${ls.up_falling ? "하락 중 ✅" : "하락 아님"} · 40일선 ${ls.above40 ? "위 ✅" : "아래"} · 20일선 ${ls.ma20 != null ? Number(ls.ma20).toLocaleString() : "-"}${ls.dist20_pct != null ? ` (지금 ${ls.dist20_pct >= 0 ? "+" : ""}${ls.dist20_pct}%)` : ""} — 조건이 맞은 상태에서 20일선 위로 돌파하면 매수`;
    if (key === "dip" && ls.status === "없음") st = `관망 · 200일선 ${ls.above200 ? "위 ✅" : "아래 (매수 안 함)"} · 2일 RSI ${ls.rsi2} — 200일선 위에서 10 아래로 마감하면 매수`;
    if (key === "dip" && ls.status === "보유") st = `💼 보유 · 진입 ${escHtml(ls.entry_kst)} ${Number(ls.entry).toLocaleString()} · 이익 실현: 종가 > 5일선 ${Number(ls.line).toLocaleString()} · 남은 ${ls.days_left}일 · 비상 손절 ${Number(ls.stop).toLocaleString()} · 지금 <b class="${ls.r_now >= 0 ? "pos" : "neg"}">${ls.r_now >= 0 ? "+" : ""}${ls.r_now}R</b>`;
    if ((key === "tl_hour" || key === "tl_day") && ls.status === "없음") st = `관망 · 노란 하락선 ${ls.line != null ? Number(ls.line).toLocaleString() : "없음"}${ls.line != null ? ` (닿음 ${ls.touches}번)` : ""} · 큰 흐름 ${ls.regime_up ? "상승 ✅" : "하락 — 매수 안 함"}${key === "tl_hour" && ls.aligned != null ? ` · 정배열(5>25>75) ${ls.aligned ? "✅" : "아님 — 매수 안 함"}` : ""}`;
    if (key === "majortl") {
      const dn = ls.down, up = ls.up;
      st = (dn ? `하락 추세선(노랑) 지금 <b>${Number(dn.now).toLocaleString()}</b> · 고점 ${dn.touches}번 닿음 — 1시간봉 종가가 위로 마감하면 돌파 알림` : "살아 있는 하락 추세선 없음")
        + "<br>" + (up ? `상승 추세선(연노랑 점선) 지금 <b>${Number(up.now).toLocaleString()}</b> · 저점 ${up.touches}번 닿음 — 아래로 마감하면 이탈 알림` : "살아 있는 상승 추세선 없음");
      rows.push(`<div class="fut-ladder"><b>${title}</b> (${escHtml(L.rule || "")})<br>${st}</div>`);
      continue;
    }
    if (key === "bigtrend") {
      st = ls.status === "진행 중"
        ? `🌊 큰 추세 진행 중 · ${escHtml(ls.since)} 시작 (${Number(ls.start_px).toLocaleString()}) 뒤 <b class="${ls.gain_pct >= 0 ? "pos" : "neg"}">${ls.gain_pct >= 0 ? "+" : ""}${ls.gain_pct}%</b> · 끝 기준 180일 하단 추세선 ${ls.end_line != null ? Number(ls.end_line).toLocaleString() : "-"}`
        : `관망 · 180일 상단 추세선 ${ls.up_line != null ? Number(ls.up_line).toLocaleString() : "-"}${ls.dist_pct != null ? ` (지금 ${ls.dist_pct >= 0 ? "+" : ""}${ls.dist_pct}%)` : ""} · 200일선 ${ls.bull ? "위·상승 ✅" : "조건 안 맞음"}`;
      rows.push(`<div class="fut-ladder"><b>${title}</b> (${escHtml(L.rule || "")})<br>${st}<br><span class="muted">최근 2년 시작 신호 ${L.n_starts || 0}번 · 매매 기록 없는 참고 알림</span></div>`);
      continue;
    }
    if (key === "short") {
      if (ls.status === "숏 보유") st = `🔻 숏 보유 · 진입 ${escHtml(ls.entry_kst)} ${Number(ls.entry).toLocaleString()} · 되사기 기준 ${escHtml(ls.line_name)} ${Number(ls.line).toLocaleString()} 위 마감 · 손절 ${Number(ls.stop).toLocaleString()} · 지금 <b class="${ls.r_now >= 0 ? "pos" : "neg"}">${ls.r_now >= 0 ? "+" : ""}${ls.r_now}R</b>`;
      else if (ls.status === "숏 신호") st = `🔴 숏 신호 — 다음 봉 시가 숏 (기준가 ${ls.ref})`;
      else st = `관망 · ${ls.down ? "200선 아래·하락 (숏 가능 구간)" : "200선 위 또는 상승 중 (숏 안 함)"}${ls.dist200_pct != null ? ` · 200선 대비 ${ls.dist200_pct >= 0 ? "+" : ""}${ls.dist200_pct}%` : ""}`;
    }
    rows.push(`<div class="fut-ladder"><b>${title}</b> (${escHtml(L.rule || "")})<br>${st}<br><span class="muted">${lb.n ? `과거 ${lb.since || ""}부터 ${lb.n}회 · 승률 ${lb.win}% · 1회 평균 ${lb.avg_r >= 0 ? "+" : ""}${lb.avg_r}R · 마이크로 $${Number(lb.micro_total || 0).toLocaleString()}` : "과거 성적: 아직 거래 없음"} · 운영 시작 뒤 ${lv.n || 0}회 $${Number(lv.micro_total || 0).toLocaleString()}</span></div>`);
  }
  $("futStateBox").innerHTML = rows.join("");

  const kindTxt = { BUY: "🟢 매수 신호", BUY_NEAR: "🟩 매수 임박", HALF: "🟡 절반 매도", SELL_ALL: "🟡 전부 매도", SELL_NEAR: "🟧 매도 임박", SELL_REST: "🔴 나머지 매도", REST_NEAR: "🟥 나머지 매도 임박", STOP: "⛔ 손절",
    L_BUY_NEAR: "🪜🟩 사다리 매수 임박", L_BUY: "🪜🟢 사다리 매수", L_SELL_NEAR: "🪜🟧 사다리 매도 임박", L_SELL: "🪜🔴 사다리 매도", L_STOP: "🪜⛔ 사다리 비상 손절",
    R_BUY_NEAR: "🔄🟩 120선 회복 매수 임박", R_BUY: "🔄🟢 120선 회복 매수", R_SELL_NEAR: "🔄🟧 120선 회복 매도 임박", R_SELL: "🔄🔴 120선 회복 매도", R_STOP: "🔄⛔ 120선 회복 비상 손절",
    S_SHORT_NEAR: "🔻🟧 숏 임박", S_SHORT: "🔻🔴 숏 진입", S_COVER_NEAR: "🔻🟩 되사기 임박", S_COVER: "🔻🟢 되사기", S_STOP: "🔻⛔ 숏 손절",
    B_BUY_NEAR: "📈🟩 돌파 매수 임박", B_BUY: "📈🟢 돌파 매수", B_SELL_NEAR: "📈🟧 돌파 매도 임박", B_SELL: "📈🔴 돌파 전부 매도", B_STOP: "📈⛔ 돌파 손절",
    B_HALF: "📈🟡 돌파 절반 매도(50일선)", B_HALF_TL: "📈🟡 돌파 절반 매도(추세선)", B_SELL_REST: "📈🔴 돌파 나머지 매도(추세선)", B_ADD: "📈➕ 돌파 추가 매수", V_ADD: "🔁➕ 반전 추가 매수", P_BUY_NEAR: "🎯🟩 반등 매수 임박", P_BUY: "🎯🟢 반등 매수", P_SELL: "🎯🔴 반등 매도", P_STOP: "🎯⛔ 반등 손절", M_UP: "📐🟢 주요 추세선 돌파", M_DN: "📐🔴 주요 추세선 이탈", Y_BUY: "📐⭐🟢 추세선 상급 매수", Y_SELL: "📐🔴 추세선 전략 매도", Y_STOP: "📐⛔ 추세선 손절", Y_SELL_NEAR: "📐🟧 추세선 매도 임박",
    Z_BUY: "📐🟢 일봉 추세선 매수", Z_SELL: "📐🔴 일봉 추세선 매도", Z_STOP: "📐⛔ 일봉 추세선 손절", Z_SELL_NEAR: "📐🟧 일봉 추세선 매도 임박", B_REST_NEAR: "📈🟥 추세선 매도 임박",
    V_BUY_NEAR: "🔁🟩 반전 매수 임박", V_BUY: "🔁🟢 반전 매수", V_SELL_NEAR: "🔁🟧 반전 매도 임박", V_SELL: "🔁🔴 반전 매도", V_STOP: "🔁⛔ 반전 손절",
    T_NEAR: "🌊 큰 추세 시작 임박", T_START: "🌊🚀 큰 추세 시작", T_END: "🌊🏁 큰 추세 끝" };
  const evAll = [...(it.recent_events || []), ...((it.ladder && it.ladder.recent_events) || []), ...((it.reclaim && it.reclaim.recent_events) || []), ...((it.short && it.short.recent_events) || []), ...((it.breakout && it.breakout.recent_events) || []), ...((it.bigtrend && it.bigtrend.recent_events) || []), ...((it.reversal && it.reversal.recent_events) || []), ...((it.dip && it.dip.recent_events) || []), ...((it.majortl && it.majortl.recent_events) || []), ...((it.tl_hour && it.tl_hour.recent_events) || []), ...((it.tl_day && it.tl_day.recent_events) || [])].sort((a, b) => b.ts - a.ts).slice(0, 16);
  $("futEvents").innerHTML = evAll
    .map((e) => `<tr><td>${e.bar_kst}</td><td>${kindTxt[e.kind] || e.kind}</td><td class="num">${Number(e.price).toLocaleString()}</td><td class="muted">${escHtml(e.text)}</td></tr>`)
    .join("") || `<tr><td class="muted">최근 신호 없음</td></tr>`;

  const b = it.backtest || {};
  $("futBacktest").innerHTML = b.n
    ? `<div class="fut-bt">${b.since}부터 <b>${b.n}회</b> · 승률 ${b.win}% · 1회 평균 <b class="${b.avg_r >= 0 ? "pos" : "neg"}">${b.avg_r >= 0 ? "+" : ""}${b.avg_r}R</b> · 마이크로 합계 <b class="${b.micro_total >= 0 ? "pos" : "neg"}">$${Number(b.micro_total).toLocaleString()}</b> · 최대 손실 구간 $${Number(b.micro_mdd).toLocaleString()}${it.code === "CL" ? "" : " (2계약 기준)"}</div>`
    : `<div class="muted">거래 없음</div>`;
  $("futTrades").innerHTML = (it.recent_trades || [])
    .map((t) => `<tr><td>${t.entry_kst}</td><td>${t.exit_kst}</td><td class="num ${t.r >= 0 ? "pos" : "neg"}">${t.r >= 0 ? "+" : ""}${t.r}</td><td class="num ${t.micro >= 0 ? "pos" : "neg"}">${t.micro}</td></tr>`)
    .join("");
}

// 눌러서 숨긴 자동 추세선 (종목·봉마다 이 브라우저에 기억)
const FUT_HIDE_KEY = "fut_hidden_lines_v1";
function futHiddenAll() { try { return JSON.parse(localStorage.getItem(FUT_HIDE_KEY) || "{}"); } catch { return {}; } }
function futHiddenLines(id) { return futHiddenAll()[id] || []; }
function futSetHiddenLines(id, list) {
  const all = futHiddenAll();
  if (list.length) all[id] = [...new Set(list)]; else delete all[id];
  localStorage.setItem(FUT_HIDE_KEY, JSON.stringify(all));
  futShowHiddenBtn(id);
}
function futShowHiddenBtn(id) {
  const n = futHiddenLines(id).length;
  $("futShowAuto").style.display = n ? "" : "none";
  $("futShowAuto").textContent = `👁 숨긴 자동선 ${n}개 보이기`;
}

function drawFutChart(cd) {
  const el = $("futChart");
  if (fut.chart) { try { fut.chart.remove(); } catch {} }
  el.innerHTML = "";
  fut.chart = LightweightCharts.createChart(el, {
    layout: { background: { type: "solid", color: "#05070a" }, textColor: "#a0aec0", fontSize: 11.5 },
    grid: { vertLines: { color: "rgba(38,49,68,0.45)", style: 2 }, horzLines: { color: "rgba(38,49,68,0.45)", style: 2 } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: "#222c3c" },
    timeScale: { borderColor: "#222c3c", timeVisible: true, secondsVisible: false, rightOffset: 6, minBarSpacing: 0.01 },
    autoSize: true,
  });
  const cs = fut.chart.addCandlestickSeries({ upColor: "#26a69a", downColor: "#ef5350", borderUpColor: "#26a69a", borderDownColor: "#ef5350", wickUpColor: "#26a69a", wickDownColor: "#ef5350" });
  cs.setData(cd.candles || []);
  const line = (data, color, w = 2, dashed = false) => {
    const s = fut.chart.addLineSeries({ color, lineWidth: w, lineStyle: dashed ? 2 : 0, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
    s.setData(data || []);
  };
  line(cd.ma20, "#2962ff");
  line(cd.ma60, "#ff9800", 1);
  line(cd.ma200, "#00897b");
  // 자동 추세선 (눌러서 숨긴 선은 빼고)
  const drawId = `FUT_${fut.sel}_${fut.iv}`, hid = futHiddenLines(drawId), auto = [];
  (cd.trendlines || []).forEach((t) => {
    const name = t.label.replace(/ \(닿음.*$/, "");
    if (hid.includes(name)) return;
    const s = fut.chart.addLineSeries({ color: t.color, lineWidth: t.width || 2, lineStyle: t.dashed ? 2 : 0, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false });
    s.setData(t.points || []);
    let on = true;
    auto.push({
      label: t.label, color: t.color, points: t.points || [], visible: () => on, back: "숨겼습니다 · \"숨긴 자동선 보이기\"를 누르면 다시 나옵니다",
      hide: () => { on = false; s.applyOptions({ visible: false }); futSetHiddenLines(drawId, [...futHiddenLines(drawId), name]); },
    });
  });
  futShowHiddenBtn(drawId);
  // 신호 표시는 100일 안쪽으로 볼 때만 (넓게 보면 글자가 겹쳐 가격을 가림)
  if ((cd.markers || []).length) {
    let on = null;
    fut.chart.timeScale().subscribeVisibleTimeRangeChange((r) => {
      const want = !!r && r.to - r.from <= 100 * 86400;
      if (want !== on) { on = want; cs.setMarkers(want ? cd.markers : []); fut.marksOn = want; }
    });
  }
  attachDrawings(drawId, cd.candles || [], cs, { auto,
    chart: fut.chart, bar: $("futDrawBar"), container: el, log: false, kind: "futures", redraw: () => drawFutChart(cd),
  });
  const cds = cd.candles || [];
  fut.lastTime = cds.length ? cds[cds.length - 1].time : 0;
  fut.firstTime = cds.length ? cds[0].time : 0;
  futApplyRange();
  // 차트 크기가 정해진 뒤 한 번 더 (처음 그릴 때 크기가 0이면 기간 설정이 무시됨)
  setTimeout(futApplyRange, 120);
  setTimeout(futApplyRange, 600);
}

// 보이는 기간: 1주 ~ 1년 / 전체
function futApplyRange() {
  if (!fut.chart || !fut.lastTime) return;
  const ts = fut.chart.timeScale();
  if (!fut.days) { ts.fitContent(); return; }
  const from = Math.max(fut.firstTime, fut.lastTime - fut.days * 86400);
  try {
    ts.setVisibleRange({ from, to: fut.lastTime });
  } catch {
    ts.fitContent();
  }
}

// 크게 보기
function futIsFocus() {
  return $("futChartCard")?.classList.contains("focus");
}
function futSetFocus(on, fromFsEvent = false) {
  const card = $("futChartCard");
  card.classList.toggle("focus", on);
  document.body.classList.toggle("chart-focus-mode", on);
  if (on) enterFullscreen(card);
  else if (!fromFsEvent) exitFullscreen();
  $("futFocusBtn").textContent = on ? "✕ 전체화면 닫기" : "⛶ 전체화면";
  setTimeout(futApplyRange, 80);
}

function setupFutures() {
  if (!$("tab-futures")) return;
  $("futFocusBtn").addEventListener("click", () => futSetFocus(!futIsFocus()));
  ["futCalcCap", "futCalcRisk"].forEach((id) => $(id).addEventListener("input", renderFutCalc));
  $("futPosAdd").addEventListener("click", () => {
    const code = $("futPosCode").value, entry = Number($("futPosEntry").value);
    if (!entry) { alert("진입가를 넣어 주세요"); return; }
    const p = futLoadPos();
    p[code] = { entry, qty: Math.max(1, Number($("futPosQty").value) || 1), size: $("futPosSize").value, stop: Number($("futPosStop").value) || null };
    futSavePos(p);
    renderFutPositions();
  });
  $("futSymGroup").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b || !fut.data) return;
    fut.sel = b.dataset.code;
    renderFutCards();
    renderFutDetail();
  });
  $("futRangeGroup").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    fut.days = Number(b.dataset.days);
    const it = fut.data && (fut.data.items || []).find((x) => x.code === fut.sel);
    if (it && fut.charts[it.code]) futShowChart(it);
  });
  document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "select" || tag === "textarea") return;
    if (!$("tab-futures").classList.contains("active")) return;
    if (e.key === "Escape" && futIsFocus()) { futSetFocus(false); return; }
    if ((e.key === "f" || e.key === "F" || e.key === "ㄹ") && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      futSetFocus(!futIsFocus());
    }
  });
  $("futReloadBtn").addEventListener("click", () => loadFutures(true));
  $("futShowAuto").addEventListener("click", () => {
    futSetHiddenLines(`FUT_${fut.sel}_${fut.iv}`, []);
    const it = fut.data && (fut.data.items || []).find((x) => x.code === fut.sel);
    if (it && fut.charts[it.code]) futShowChart(it);
  });
  $("futAutoRefresh").addEventListener("change", futSetupTimer);
  $("futIntervalGroup").addEventListener("click", (e) => {
    const b = e.target.closest(".seg-btn");
    if (!b) return;
    fut.iv = b.dataset.iv;
    const span = (((fut.data && fut.data.items) || []).find((x) => x.code === fut.sel)?.chart_days || {})[fut.iv];
    if (fut.iv === "5m") fut.days = 7;      // 5분봉은 1주부터 보여 줌
    else if (span && fut.days > span + 7) fut.days = 0;
    renderFutDetail();
  });
}

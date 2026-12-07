/**
 * OpenSight — Global Open-Source Intelligence (OSINT) Browser
 * Interactive World Map, Omnibox Search, Click-to-Investigate Reverse Lookup,
 * Pinned Leads, XAI Attribution, and Stateless Multi-Provider AI Analyst
 * (Local Ollama / OpenAI / Google Gemini / Anthropic Claude).
 */

(function () {
  'use strict';

  const AI_STORAGE_KEY = 'opensight_ai_settings_v1';
  const PINS_STORAGE_KEY = 'opensight_pinned_leads_v1';

  const REGION_VIEWPORTS = {
    GLOBAL: { center: [24.0, 15.0], zoom: 2 },
    NORTH_AMERICA: { center: [42.0, -98.0], zoom: 4 },
    SOUTH_AMERICA: { center: [-14.0, -60.0], zoom: 3 },
    EUROPE: { center: [51.0, 14.0], zoom: 4 },
    MIDDLE_EAST: { center: [26.0, 44.0], zoom: 4 },
    AFRICA: { center: [4.0, 20.0], zoom: 3 },
    ASIA_PACIFIC: { center: [22.0, 114.0], zoom: 3 },
    ARCTIC_POLAR: { center: [73.0, -15.0], zoom: 3 },
  };

  const DEFAULT_AI_CONFIG = {
    provider: 'ollama',
    model: 'mistral',
    baseUrl: 'http://localhost:11434',
    apiKey: '',
    eraseOnClose: true,
  };

  // -------------------------------------------------------------------------
  // Application State
  // -------------------------------------------------------------------------
  const state = {
    isOnline: true,
    strictOsint: true,
    query: '',
    hoursBack: 72,
    selectedRegion: 'GLOBAL',
    selectedDomain: 'ALL',
    activeTab: 'LIVE', // 'LIVE' | 'PINNED'
    clusters: [],
    pinnedClusters: loadPinnedLeads(),
    activeClusterId: null,
    aiConfig: loadAIConfig(),
    serverAiInfo: null,
    userLocation: null,
    userLocationMarker: null,
    hasUserSearched: false,
    map: null,
    layers: {
      clusters: null,
      cables: null,
      chokepoints: null,
    },
    clickPopup: null,
  };

  // -------------------------------------------------------------------------
  // DOM References
  // -------------------------------------------------------------------------
  const el = {
    zuluClock: document.getElementById('zulu-clock'),
    feedDot: document.getElementById('feed-dot'),
    feedSourceLabel: document.getElementById('feed-source-label'),
    aiStatusDot: document.getElementById('ai-status-dot'),
    aiProviderLabel: document.getElementById('ai-provider-label'),
    btnAiSettings: document.getElementById('btn-ai-settings'),
    modeCheckbox: document.getElementById('mode-checkbox'),
    modeLabel: document.getElementById('mode-label'),
    btnExportIntsum: document.getElementById('btn-export-intsum'),
    btnRefresh: document.getElementById('btn-refresh'),

    // Omnibox & Filters
    searchForm: document.getElementById('osint-search-form'),
    omniboxInput: document.getElementById('omnibox-input'),
    btnClearSearch: document.getElementById('btn-clear-search'),
    timeframeSelect: document.getElementById('timeframe-select'),
    regionSelect: document.getElementById('region-select'),
    domainChips: document.getElementById('domain-chips'),
    strictOsintCheckbox: document.getElementById('strict-osint-checkbox'),
    strictOsintLabel: document.getElementById('strict-osint-label'),

    // Metric Chips
    chipTotalEvents: document.getElementById('chip-total-events'),
    chipClusters: document.getElementById('chip-clusters'),
    chipCritical: document.getElementById('chip-critical'),
    chipUncertainty: document.getElementById('chip-uncertainty'),
    clusterCountBadge: document.getElementById('cluster-count-badge'),
    pinnedCountBadge: document.getElementById('pinned-count-badge'),

    // Sidebar Tabs & Feed
    clustersSidebar: document.getElementById('clusters-sidebar'),
    btnMyLocation: document.getElementById('btn-my-location'),
    btnToggleSidebar: document.getElementById('btn-toggle-sidebar'),
    toggleSidebarLabel: document.getElementById('toggle-sidebar-label'),
    tabLiveFeed: document.getElementById('tab-live-feed'),
    tabPinnedLeads: document.getElementById('tab-pinned-leads'),
    clustersFeedList: document.getElementById('clusters-feed-list'),

    // Map Layer Toggles
    layerCables: document.getElementById('layer-cables'),
    layerChokepoints: document.getElementById('layer-chokepoints'),

    // Drawer
    threatInspector: document.getElementById('threat-inspector'),
    inspectorOverlay: document.getElementById('inspector-overlay'),
    btnCloseDrawer: document.getElementById('btn-close-drawer'),
    btnDrawerPin: document.getElementById('btn-drawer-pin'),
    drawerBadge: document.getElementById('drawer-badge'),
    drawerDomainBadge: document.getElementById('drawer-domain-badge'),
    drawerClusterId: document.getElementById('drawer-cluster-id'),
    drawerTitle: document.getElementById('drawer-title'),
    drawerSector: document.getElementById('drawer-sector'),
    drawerCoords: document.getElementById('drawer-coords'),
    drawerConfidenceBadge: document.getElementById('drawer-confidence-badge'),
    drawerThreatScore: document.getElementById('drawer-threat-score'),
    drawerThreatMeter: document.getElementById('drawer-threat-meter'),
    drawerUncertainty: document.getElementById('drawer-uncertainty'),
    drawerDomainsCount: document.getElementById('drawer-domains-count'),
    drawerAdversary: document.getElementById('drawer-adversary'),
    drawerTrajectory: document.getElementById('drawer-trajectory'),

    probBarS0: document.getElementById('prob-bar-s0'),
    probValS0: document.getElementById('prob-val-s0'),
    probBarS1: document.getElementById('prob-bar-s1'),
    probValS1: document.getElementById('prob-val-s1'),
    probBarS2: document.getElementById('prob-bar-s2'),
    probValS2: document.getElementById('prob-val-s2'),
    probBarS3: document.getElementById('prob-bar-s3'),
    probValS3: document.getElementById('prob-val-s3'),

    btnEnhanceAi: document.getElementById('btn-enhance-ai'),
    drawerAiBadge: document.getElementById('drawer-ai-badge'),
    drawerBluf: document.getElementById('drawer-bluf'),
    drawerImpact: document.getElementById('drawer-impact'),
    drawerCcir: document.getElementById('drawer-ccir'),

    aiQaForm: document.getElementById('ai-qa-form'),
    aiQaInput: document.getElementById('ai-qa-input'),
    btnAskAi: document.getElementById('btn-ask-ai'),
    aiQaResponse: document.getElementById('ai-qa-response'),

    drawerXaiBars: document.getElementById('drawer-xai-bars'),
    drawerCounterfactual: document.getElementById('drawer-counterfactual'),
    drawerContactsList: document.getElementById('drawer-contacts-list'),
    drawerSourcesList: document.getElementById('drawer-sources-list'),

    // AI Settings Modal
    aiSettingsModal: document.getElementById('ai-settings-modal'),
    btnCloseAiSettings: document.getElementById('btn-close-ai-settings'),
    aiProviderSelect: document.getElementById('ai-provider-select'),
    aiModelInput: document.getElementById('ai-model-input'),
    ollamaModelsHint: document.getElementById('ollama-models-hint'),
    aiBaseUrlGroup: document.getElementById('ai-baseurl-group'),
    aiBaseUrlInput: document.getElementById('ai-baseurl-input'),
    aiApiKeyGroup: document.getElementById('ai-apikey-group'),
    aiApiKeyInput: document.getElementById('ai-apikey-input'),
    aiEraseOnClose: document.getElementById('ai-erase-on-close'),
    aiTestResult: document.getElementById('ai-test-result'),
    btnClearAiKey: document.getElementById('btn-clear-ai-key'),
    btnTestAi: document.getElementById('btn-test-ai'),
    btnSaveAi: document.getElementById('btn-save-ai'),

    // Digest Modal
    intsumModal: document.getElementById('intsum-modal'),
    btnCloseIntsum: document.getElementById('btn-close-intsum'),
    btnDigestTop: document.getElementById('btn-digest-top'),
    btnDigestPinned: document.getElementById('btn-digest-pinned'),
    intsumPre: document.getElementById('intsum-pre'),
    btnCopyIntsum: document.getElementById('btn-copy-intsum'),
    btnDownloadIntsum: document.getElementById('btn-download-intsum'),
  };

  // -------------------------------------------------------------------------
  // 1. Client-Side Storage Helpers (Multi-User Safe)
  // -------------------------------------------------------------------------
  function loadAIConfig() {
    try {
      const sess = sessionStorage.getItem(AI_STORAGE_KEY);
      if (sess) return Object.assign({}, DEFAULT_AI_CONFIG, JSON.parse(sess));
      const loc = localStorage.getItem(AI_STORAGE_KEY);
      if (loc) return Object.assign({}, DEFAULT_AI_CONFIG, JSON.parse(loc));
    } catch (_) {}
    return Object.assign({}, DEFAULT_AI_CONFIG);
  }

  function saveAIConfig(cfg) {
    state.aiConfig = Object.assign({}, DEFAULT_AI_CONFIG, cfg);
    try {
      if (state.aiConfig.eraseOnClose) {
        sessionStorage.setItem(AI_STORAGE_KEY, JSON.stringify(state.aiConfig));
        localStorage.removeItem(AI_STORAGE_KEY);
      } else {
        localStorage.setItem(AI_STORAGE_KEY, JSON.stringify(state.aiConfig));
        sessionStorage.removeItem(AI_STORAGE_KEY);
      }
    } catch (_) {}
    updateAIHeaderPill();
  }

  function getAIRequestHeaders() {
    const cfg = state.aiConfig || DEFAULT_AI_CONFIG;
    const headers = {
      'Content-Type': 'application/json',
      'X-LLM-Provider': cfg.provider || 'ollama',
      'X-LLM-Model': cfg.model || 'mistral',
    };
    if (cfg.apiKey) headers['X-LLM-Api-Key'] = cfg.apiKey;
    if (cfg.baseUrl) headers['X-LLM-Base-Url'] = cfg.baseUrl;
    return headers;
  }

  function loadPinnedLeads() {
    try {
      const raw = localStorage.getItem(PINS_STORAGE_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch (_) {
      return [];
    }
  }

  function savePinnedLeads() {
    try {
      localStorage.setItem(PINS_STORAGE_KEY, JSON.stringify(state.pinnedClusters));
    } catch (_) {}
    if (el.pinnedCountBadge) {
      el.pinnedCountBadge.textContent = String(state.pinnedClusters.length);
    }
  }

  function isClusterPinned(clusterId) {
    return state.pinnedClusters.some((c) => c.cluster_id === clusterId);
  }

  function togglePinCluster(clusterSummary) {
    if (!clusterSummary || !clusterSummary.cluster_id) return;
    const exists = isClusterPinned(clusterSummary.cluster_id);
    if (exists) {
      state.pinnedClusters = state.pinnedClusters.filter(
        (c) => c.cluster_id !== clusterSummary.cluster_id
      );
    } else {
      state.pinnedClusters.unshift(clusterSummary);
    }
    savePinnedLeads();
    renderCurrentSidebarTab();
    updateDrawerPinButton();
  }

  // -------------------------------------------------------------------------
  // 2. Live UTC Clock
  // -------------------------------------------------------------------------
  function updateZuluClock() {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, '0');
    if (el.zuluClock) {
      el.zuluClock.textContent = `${pad(now.getUTCHours())}:${pad(now.getUTCMinutes())}:${pad(now.getUTCSeconds())}Z`;
    }
  }
  setInterval(updateZuluClock, 1000);
  updateZuluClock();

  // -------------------------------------------------------------------------
  // 3. World Map Initialization & Click-to-Investigate
  // -------------------------------------------------------------------------
  function initMap() {
    state.map = L.map('tactical-map', {
      center: [24.0, 15.0],
      zoom: 2,
      minZoom: 2,
      maxZoom: 12,
      worldCopyJump: true,
    });

    const esriDarkCanvas = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
      { attribution: '&copy; Esri, OpenStreetMap | OpenSight OSINT', maxZoom: 16 }
    );
    const satellite = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      { attribution: '&copy; Esri, Maxar | OpenSight OSINT', maxZoom: 18 }
    );
    const osm = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap',
      maxZoom: 19,
    });

    esriDarkCanvas.addTo(state.map);
    L.control
      .layers(
        {
          'Dark Canvas (Keyless)': esriDarkCanvas,
          'World Satellite': satellite,
          'OpenStreetMap': osm,
        },
        null,
        { position: 'bottomleft' }
      )
      .addTo(state.map);

    state.layers.cables = L.layerGroup().addTo(state.map);
    state.layers.chokepoints = L.layerGroup().addTo(state.map);
    state.layers.clusters = L.layerGroup().addTo(state.map);

    if (el.layerCables) {
      el.layerCables.addEventListener('change', (e) => {
        if (e.target.checked) state.map.addLayer(state.layers.cables);
        else state.map.removeLayer(state.layers.cables);
      });
    }
    if (el.layerChokepoints) {
      el.layerChokepoints.addEventListener('change', (e) => {
        if (e.target.checked) state.map.addLayer(state.layers.chokepoints);
        else state.map.removeLayer(state.layers.chokepoints);
      });
    }

    // Click-to-Investigate anywhere on the globe
    state.map.on('click', async (evt) => {
      const { lat, lng } = evt.latlng;
      try {
        const res = await fetch(`/api/geocode/reverse?lat=${lat.toFixed(3)}&lon=${lng.toFixed(3)}`);
        if (!res.ok) return;
        const loc = await res.json();
        const locName = loc.location_name || 'this area';
        const qVal = loc.suggested_query || locName;

        const popupHtml = `
          <div style="font-family:'Inter',sans-serif; color:#fff; font-size:12px; min-width:170px;">
            <div style="font-family:'Chakra Petch',sans-serif; color:#00f0ff; font-weight:700; margin-bottom:4px;">
              ${escapeHtml(locName)}
            </div>
            <div style="color:#8b9bb4; font-size:11px; margin-bottom:8px;">
              ${lat.toFixed(2)}°, ${lng.toFixed(2)}° • ${escapeHtml(formatLabel(loc.region))}
            </div>
            <button
              id="btn-popup-investigate"
              style="width:100%; background:rgba(0,240,255,0.18); border:1px solid #00f0ff; color:#fff; padding:5px 8px; border-radius:4px; cursor:pointer; font-family:'Chakra Petch',sans-serif; font-size:11px; font-weight:700;"
            >
              SEARCH OSINT NEAR ${escapeHtml(locName.toUpperCase())} &rarr;
            </button>
          </div>
        `;

        state.clickPopup = L.popup().setLatLng([lat, lng]).setContent(popupHtml).openOn(state.map);
        setTimeout(() => {
          const btn = document.getElementById('btn-popup-investigate');
          if (btn) {
            btn.addEventListener('click', () => {
              state.map.closePopup();
              runOmniboxSearch(qVal);
            });
          }
        }, 30);
      } catch (err) {
        console.warn('[OpenSight] Reverse lookup error:', err);
      }
    });
  }

  // -------------------------------------------------------------------------
  // 4. Global Strategic Infrastructure Layers
  // -------------------------------------------------------------------------
  async function loadInfrastructureLayers() {
    try {
      const res = await fetch('/api/layers/global');
      if (!res.ok) return;
      const geojson = await res.json();

      state.layers.cables.clearLayers();
      state.layers.chokepoints.clearLayers();

      (geojson.features || []).forEach((feature) => {
        const props = feature.properties || {};
        const geom = feature.geometry || {};

        if (geom.type === 'LineString') {
          const latLngs = geom.coordinates.map(([lon, lat]) => [lat, lon]);
          const line = L.polyline(latLngs, {
            color: '#00f0ff',
            weight: 2.5,
            opacity: 0.7,
            dashArray: '6, 6',
          });
          line.bindPopup(`
            <div style="font-family:'Inter',sans-serif; color:#fff; font-size:12px;">
              <strong style="color:#00f0ff;">${escapeHtml(props.name)}</strong><br/>
              <span style="color:#8b9bb4; font-size:11px;">${escapeHtml(props.type)}</span>
              <p style="margin-top:5px; color:#cbd5e1;">${escapeHtml(props.strategic_relevance)}</p>
            </div>
          `);
          state.layers.cables.addLayer(line);
        } else if (geom.type === 'Point') {
          const [lon, lat] = geom.coordinates;
          const cpIcon = L.divIcon({
            className: 'tactical-cp-marker',
            html: `<div style="width:16px; height:16px; background:rgba(255,183,3,0.22); border:1.5px solid #ffb703; transform:rotate(45deg); box-shadow:0 0 8px rgba(255,183,3,0.4);"></div>`,
            iconSize: [16, 16],
            iconAnchor: [8, 8],
          });
          const marker = L.marker([lat, lon], { icon: cpIcon });
          marker.bindPopup(`
            <div style="font-family:'Inter',sans-serif; color:#fff; font-size:12px;">
              <strong style="color:#ffb703;">${escapeHtml(props.name)}</strong><br/>
              <span style="color:#8b9bb4; font-size:11px;">${escapeHtml(props.type)}</span>
              <p style="margin-top:5px; color:#cbd5e1;">${escapeHtml(props.strategic_relevance)}</p>
            </div>
          `);
          state.layers.chokepoints.addLayer(marker);
        }
      });
    } catch (err) {
      console.warn('[OpenSight] Failed loading global infrastructure layers:', err);
    }
  }

  // -------------------------------------------------------------------------
  // 5. Fetch Global Intelligence & Analytics
  // -------------------------------------------------------------------------
  let activeIntelController = null;

  async function loadIntel(forceRefresh = false) {
    if (activeIntelController) {
      activeIntelController.abort();
    }
    activeIntelController = new AbortController();
    const { signal } = activeIntelController;

    if (el.clustersFeedList && state.activeTab === 'LIVE') {
      el.clustersFeedList.innerHTML = `
        <div class="loading-state">
          <div class="loading-spinner"></div>
          <p>${state.query ? `Searching global OSINT for "${escapeHtml(state.query)}"...` : 'Gathering Worldwide Open-Source Intelligence...'}</p>
        </div>
      `;
    }

    try {
      const params = new URLSearchParams({
        q: state.query,
        online: String(state.isOnline),
        region: state.selectedRegion,
        domain: state.selectedDomain,
        hours: String(state.hoursBack),
        refresh: String(forceRefresh),
        strict: String(state.strictOsint),
      });
      const res = await fetch(`/api/intel?${params.toString()}`, { signal });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const payload = await res.json();

      state.clusters = payload.clusters || [];
      updateFeedSourceBadge(payload.feed_source);
      renderCurrentSidebarTab();
      renderMapClusters(state.clusters, state.hasUserSearched);
      await loadAnalytics();
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      console.error('[OpenSight] Error fetching intel:', err);
      if (el.clustersFeedList) {
        el.clustersFeedList.innerHTML = `
          <div class="loading-state" style="color:#ff3366;">
            <p>Failed to load intelligence feed: ${escapeHtml(err.message)}</p>
            <div style="display:flex; gap:8px; margin-top:8px;">
              <button id="btn-retry-feed" class="btn-tactical glow-blue" type="button">RETRY</button>
              <button id="btn-switch-offline" class="btn-tactical" type="button">OFFLINE DEMO</button>
            </div>
          </div>
        `;
        const retryBtn = document.getElementById('btn-retry-feed');
        if (retryBtn) retryBtn.addEventListener('click', () => loadIntel(true));
        const offBtn = document.getElementById('btn-switch-offline');
        if (offBtn) {
          offBtn.addEventListener('click', () => {
            state.isOnline = false;
            if (el.modeCheckbox) el.modeCheckbox.checked = false;
            if (el.modeLabel) {
              el.modeLabel.textContent = 'DEMO';
              el.modeLabel.style.color = '#ffb703';
            }
            loadIntel(false);
          });
        }
      }
    }
  }

  async function loadAnalytics() {
    try {
      const res = await fetch('/api/analytics');
      if (!res.ok) return;
      const a = await res.json();
      if (el.chipTotalEvents) el.chipTotalEvents.textContent = String(a.total_events_ingested || 0);
      if (el.chipClusters) el.chipClusters.textContent = String(state.clusters.length);
      if (el.clusterCountBadge) el.clusterCountBadge.textContent = String(state.clusters.length);
      if (el.chipCritical) el.chipCritical.textContent = String((a.tier_distribution && a.tier_distribution.CRITICAL) || 0);
      if (el.chipUncertainty) {
        el.chipUncertainty.textContent = Number(a.average_epistemic_uncertainty || 0).toFixed(2);
      }
    } catch (_) {}
  }

  function updateFeedSourceBadge(feedSource) {
    if (!el.feedSourceLabel) return;
    const labels = {
      LIVE_GDELT: 'LIVE GDELT 2.0',
      LIVE_RSS: 'LIVE GLOBAL RSS',
      OFFLINE_DEMO: 'OFFLINE DEMO',
    };
    el.feedSourceLabel.textContent = labels[feedSource] || feedSource || 'LIVE WEB';
    if (el.feedDot) {
      el.feedDot.className = `pulse-dot ${feedSource === 'OFFLINE_DEMO' ? 'amber' : 'green'}`;
    }
  }

  // -------------------------------------------------------------------------
  // 6. Map Markers & Sidebar Cards (True Location Grouping)
  // -------------------------------------------------------------------------
  function getTierStyle(tierRaw) {
    const tier = (tierRaw || 'ROUTINE').toLowerCase();
    if (tier === 'critical') return { color: '#ff3366', ringClass: 'marker-red-pulse' };
    if (tier === 'elevated') return { color: '#ffb703', ringClass: 'marker-amber-pulse' };
    if (tier === 'guarded') return { color: '#00f0ff', ringClass: 'marker-cyan' };
    return { color: '#00ff88', ringClass: 'marker-green' };
  }

  function renderMapClusters(clusters, autoFit = false) {
    state.layers.clusters.clearLayers();
    if (!clusters || clusters.length === 0) return;

    // Group co-located clusters at their exact geographic coordinate
    const locationGroups = new Map();
    clusters.forEach((c) => {
      const lat = Number(c.centroid_lat || 0);
      const lon = Number(c.centroid_lon || 0);
      const key = `${lat.toFixed(1)},${lon.toFixed(1)}`;
      if (!locationGroups.has(key)) {
        locationGroups.set(key, {
          lat,
          lon,
          locationName: c.location_name || formatLabel(c.sector) || 'Global',
          items: [],
        });
      }
      locationGroups.get(key).items.push(c);
    });

    const plottedCoords = [];

    locationGroups.forEach((group) => {
      // Sort items in group by severity descending
      group.items.sort((a, b) => Number(b.threat_index || 0) - Number(a.threat_index || 0));
      const top = group.items[0];
      const count = group.items.length;
      const topScore = Math.round(Number(top.threat_index || 0));
      const { color, ringClass } = getTierStyle(top.escalation_tier);

      plottedCoords.push([group.lat, group.lon]);

      if (count === 1) {
        // Single cluster at this exact location
        const icon = L.divIcon({
          className: 'tactical-cluster-icon-wrap',
          html: `
            <div class="tactical-threat-marker ${ringClass}" style="--marker-color:${color}; cursor:pointer;">
              <div class="marker-pulse-ring" style="border-color:${color};"></div>
              <div class="marker-center-pill" style="background:${color}; color:#050811; font-weight:700; font-family:'Chakra Petch',sans-serif; font-size:11px; padding:2px 6px; border-radius:10px; box-shadow:0 0 12px ${color};">
                ${topScore}
              </div>
            </div>
          `,
          iconSize: [44, 44],
          iconAnchor: [22, 22],
        });

        const marker = L.marker([group.lat, group.lon], {
          icon,
          zIndexOffset: topScore * 10,
        });
        marker.bindTooltip(
          `
          <div style="font-family:'Chakra Petch',sans-serif; font-size:11px; font-weight:700; color:${color};">
            [${escapeHtml(top.domain_category || 'OSINT')}] ${escapeHtml(group.locationName)}
          </div>
          <div style="font-family:'Inter',sans-serif; font-size:12px; color:#fff; max-width:250px; margin-top:2px;">
            ${escapeHtml(top.representative_title)}
          </div>
          <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#8b9bb4; margin-top:4px;">
            Severity: ${Number(top.threat_index || 0).toFixed(1)}/100 | ${top.source_domains_count || 1} source(s)
          </div>
          `,
          { direction: 'top', offset: [0, -18], className: 'tactical-map-tooltip' }
        );
        marker.on('click', () => openDossierDrawer(top.cluster_id));
        state.layers.clusters.addLayer(marker);
      } else {
        // Grouped Hub Marker for multiple clusters sharing this country/location
        const icon = L.divIcon({
          className: 'tactical-cluster-icon-wrap',
          html: `
            <div class="tactical-threat-marker grouped-hub-marker ${ringClass}" style="--marker-color:${color}; cursor:pointer;">
              <div class="marker-pulse-ring" style="border-color:${color};"></div>
              <div class="marker-center-pill" style="background:${color}; color:#050811; font-weight:700; font-family:'Chakra Petch',sans-serif; font-size:11px; padding:2px 8px; border-radius:12px; box-shadow:0 0 14px ${color};">
                ${topScore}
              </div>
              <span class="hub-count-badge">&times;${count}</span>
            </div>
          `,
          iconSize: [52, 52],
          iconAnchor: [26, 26],
        });

        const marker = L.marker([group.lat, group.lon], {
          icon,
          zIndexOffset: topScore * 10 + count,
        });

        marker.bindTooltip(
          `
          <div style="font-family:'Chakra Petch',sans-serif; font-size:11px; font-weight:700; color:${color};">
            ${escapeHtml(group.locationName)} • ${count} Intelligence Clusters
          </div>
          <div style="font-family:'Inter',sans-serif; font-size:11px; color:#cbd5e1; margin-top:2px;">
            Top: ${escapeHtml(top.representative_title.slice(0, 75))}${top.representative_title.length > 75 ? '…' : ''}
          </div>
          <div style="font-family:'JetBrains Mono',monospace; font-size:10px; color:#00f0ff; margin-top:4px;">
            Click to expand all ${count} clusters
          </div>
          `,
          { direction: 'top', offset: [0, -22], className: 'tactical-map-tooltip' }
        );

        const rowsHtml = group.items
          .map((item) => {
            const st = getTierStyle(item.escalation_tier);
            return `
              <button type="button" class="hub-popup-item" data-hub-cid="${escapeHtml(item.cluster_id)}">
                <span class="hub-item-score" style="background:${st.color};">${Math.round(Number(item.threat_index || 0))}</span>
                <span class="hub-item-body">
                  <span class="hub-item-meta">${escapeHtml(item.domain_category || 'OSINT')} • ${item.source_domains_count || 1} src</span>
                  <span class="hub-item-title">${escapeHtml(item.representative_title)}</span>
                </span>
              </button>
            `;
          })
          .join('');

        const popupHtml = `
          <div class="hub-popup-wrap">
            <div class="hub-popup-header">
              <strong>${escapeHtml(group.locationName)}</strong>
              <span>${count} clusters</span>
            </div>
            <div class="hub-popup-list">${rowsHtml}</div>
          </div>
        `;

        marker.bindPopup(popupHtml, { maxWidth: 330, className: 'hub-leaflet-popup' });
        marker.on('popupopen', (evt) => {
          const popupEl = evt.popup.getElement();
          if (!popupEl) return;
          popupEl.querySelectorAll('[data-hub-cid]').forEach((btn) => {
            btn.addEventListener('click', () => {
              const cid = btn.getAttribute('data-hub-cid');
              state.map.closePopup();
              openDossierDrawer(cid);
            });
          });
        });
        state.layers.clusters.addLayer(marker);
      }
    });

    // Automatically re-center / fit the map whenever a new query or filter loads
    if (autoFit && state.map && plottedCoords.length > 0) {
      if (!state.query && state.selectedRegion === 'GLOBAL') {
        state.map.flyTo([24.0, 15.0], 2, { duration: 0.9 });
      } else if (plottedCoords.length === 1) {
        state.map.flyTo(plottedCoords[0], 4, { duration: 0.9 });
      } else {
        const bounds = L.latLngBounds(plottedCoords);
        state.map.fitBounds(bounds, { padding: [70, 70], maxZoom: 5, animate: true });
      }
    }
  }

  function renderWelcomeEmptyState() {
    if (!el.clustersFeedList) return;
    el.clustersFeedList.innerHTML = `
      <div class="empty-browser-state">
        <div class="empty-browser-icon">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#00f0ff" stroke-width="1.8"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>
        </div>
        <h3 class="empty-browser-title">Ready to Investigate</h3>
        <p class="empty-browser-sub">
          Search any country, topic, actor, or infrastructure in the bar above, or click anywhere on the world map to gather live OSINT.
        </p>
        <div class="starter-queries-label">QUICK-START INVESTIGATIONS</div>
        <div class="starter-queries-grid">
          <button type="button" class="starter-query-btn" data-starter-q="">Global Breaking OSINT</button>
          <button type="button" class="starter-query-btn" data-starter-q="Red Sea shipping">Red Sea Shipping</button>
          <button type="button" class="starter-query-btn" data-starter-q="cyberattack OR ransomware">Global Cyberattacks</button>
          <button type="button" class="starter-query-btn" data-starter-q="Taiwan Strait">Taiwan Strait</button>
          <button type="button" class="starter-query-btn" data-starter-q="subsea cable">Subsea Cables</button>
          <button type="button" class="starter-query-btn" data-starter-q="Panama Canal">Panama Canal</button>
        </div>
      </div>
    `;

    el.clustersFeedList.querySelectorAll('[data-starter-q]').forEach((btn) => {
      btn.addEventListener('click', () => {
        const q = btn.getAttribute('data-starter-q') || '';
        state.hasUserSearched = true;
        state.query = q;
        if (el.omniboxInput) el.omniboxInput.value = q;
        if (el.btnClearSearch) el.btnClearSearch.classList.toggle('hidden', !q);
        loadIntel(false);
      });
    });
  }

  function renderCurrentSidebarTab() {
    const list = state.activeTab === 'PINNED' ? state.pinnedClusters : state.clusters;
    if (el.pinnedCountBadge) el.pinnedCountBadge.textContent = String(state.pinnedClusters.length);

    if (!el.clustersFeedList) return;
    if (state.activeTab === 'LIVE' && !state.hasUserSearched) {
      renderWelcomeEmptyState();
      return;
    }
    if (!list || list.length === 0) {
      const msg =
        state.activeTab === 'PINNED'
          ? 'No pinned leads yet. Click PIN on any cluster to build your investigation watchlist.'
          : 'No intelligence clusters match the current search or filters.';
      el.clustersFeedList.innerHTML = `<div class="loading-state"><p>${msg}</p></div>`;
      return;
    }

    el.clustersFeedList.innerHTML = list
      .map((c) => {
        const tier = (c.escalation_tier || 'ROUTINE').toLowerCase();
        const score = Number(c.threat_index || 0).toFixed(1);
        const pinned = isClusterPinned(c.cluster_id);
        let barColor = 'green';
        if (tier === 'critical') barColor = 'red';
        else if (tier === 'elevated') barColor = 'amber';
        else if (tier === 'guarded') barColor = 'cyan';

        return `
        <article class="cluster-card" data-cluster-id="${escapeHtml(c.cluster_id)}" tabindex="0">
          <div class="card-top-row">
            <span class="domain-pill">${escapeHtml(c.domain_category || 'OSINT')}</span>
            <div style="display:flex; align-items:center; gap:6px;">
              <span class="tactical-badge tier-${tier}">${escapeHtml(c.escalation_tier || 'ROUTINE')}</span>
              <button class="btn-pin-sm ${pinned ? 'pinned' : ''}" data-pin-id="${escapeHtml(c.cluster_id)}" title="Pin lead">
                ${pinned ? 'PINNED' : 'PIN'}
              </button>
            </div>
          </div>

          <h3 class="card-headline">${escapeHtml(c.representative_title)}</h3>

          <div class="card-threat-bar-wrap">
            <div class="threat-bar-track">
              <div class="threat-bar-fill ${barColor}" style="width:${Math.min(100, Math.max(5, Number(c.threat_index || 0)))}%"></div>
            </div>
            <span class="threat-val-digits">${score}</span>
          </div>

          <div class="card-bottom-row">
            <div class="meta-item"><span>Location:</span> <strong style="color:#f0f4fc;">${escapeHtml(c.location_name || formatLabel(c.sector))}</strong></div>
            <div class="meta-item"><strong>${c.source_domains_count || 1}</strong> <span>outlet(s) • ${escapeHtml(c.confidence_tier || 'LOW')}</span></div>
          </div>
        </article>
      `;
      })
      .join('');

    el.clustersFeedList.querySelectorAll('.cluster-card').forEach((card) => {
      card.addEventListener('click', (evt) => {
        if (evt.target.closest('[data-pin-id]')) return;
        openDossierDrawer(card.getAttribute('data-cluster-id'));
      });
    });

    el.clustersFeedList.querySelectorAll('[data-pin-id]').forEach((btn) => {
      btn.addEventListener('click', (evt) => {
        evt.stopPropagation();
        const cid = btn.getAttribute('data-pin-id');
        const found =
          state.clusters.find((x) => x.cluster_id === cid) ||
          state.pinnedClusters.find((x) => x.cluster_id === cid);
        if (found) togglePinCluster(found);
      });
    });
  }

  // -------------------------------------------------------------------------
  // 7. Instant Deterministic Dossier Drawer + Explicit AI Enhance & Q&A
  // -------------------------------------------------------------------------
  async function openDossierDrawer(clusterId) {
    if (!clusterId) return;
    state.activeClusterId = clusterId;
    if (el.threatInspector) el.threatInspector.classList.remove('hidden');
    if (el.inspectorOverlay) el.inspectorOverlay.classList.remove('hidden');
    if (el.aiQaResponse) {
      el.aiQaResponse.classList.add('hidden');
      el.aiQaResponse.textContent = '';
    }
    if (el.aiQaInput) el.aiQaInput.value = '';
    updateDrawerPinButton();

    try {
      const res = await fetch(`/api/intel/${encodeURIComponent(clusterId)}`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      populateDrawerDetails(data);

      if (state.map && data.cluster && data.cluster.centroid_lat != null && data.cluster.centroid_lon != null) {
        state.map.flyTo([data.cluster.centroid_lat, data.cluster.centroid_lon], 5, { duration: 1.0 });
      }
    } catch (err) {
      if (el.drawerTitle) el.drawerTitle.textContent = `Could not load dossier: ${err.message}`;
    }
  }

  function closeDossierDrawer() {
    state.activeClusterId = null;
    if (el.threatInspector) el.threatInspector.classList.add('hidden');
    if (el.inspectorOverlay) el.inspectorOverlay.classList.add('hidden');
  }

  function updateDrawerPinButton() {
    if (!el.btnDrawerPin || !state.activeClusterId) return;
    const pinned = isClusterPinned(state.activeClusterId);
    el.btnDrawerPin.textContent = pinned ? 'PINNED' : 'PIN';
    el.btnDrawerPin.classList.toggle('pinned', pinned);
  }

  function populateDrawerDetails(data) {
    const c = data.cluster || {};
    const th = data.threat || {};
    const assess = data.adversarial_assessment || {};
    const xai = data.xai || {};
    const ext = data.extraction || {};
    const tier = (th.escalation_tier || 'ROUTINE').toLowerCase();

    if (el.drawerBadge) {
      el.drawerBadge.className = `tactical-badge tier-${tier}`;
      el.drawerBadge.textContent = th.escalation_tier || 'ROUTINE';
    }
    if (el.drawerDomainBadge) el.drawerDomainBadge.textContent = c.domain_category || 'OSINT';
    if (el.drawerClusterId) el.drawerClusterId.textContent = c.cluster_id || '';
    if (el.drawerTitle) el.drawerTitle.textContent = c.representative_title || '';
    if (el.drawerSector) el.drawerSector.textContent = `${c.location_name || 'Global'} (${formatLabel(c.sector)})`;
    if (el.drawerCoords) {
      el.drawerCoords.textContent = `${Number(c.centroid_lat || 0).toFixed(2)}°, ${Number(c.centroid_lon || 0).toFixed(2)}°`;
    }

    const scoreVal = Number(th.threat_index || 0);
    if (el.drawerThreatScore) el.drawerThreatScore.textContent = scoreVal.toFixed(1);
    if (el.drawerConfidenceBadge) el.drawerConfidenceBadge.textContent = `${th.confidence_tier || 'LOW'} CORROBORATION`;
    if (el.drawerThreatMeter) {
      let meterColor = 'green';
      if (tier === 'critical') meterColor = 'red';
      else if (tier === 'elevated') meterColor = 'amber';
      else if (tier === 'guarded') meterColor = 'cyan';
      el.drawerThreatMeter.className = `meter-bar-fill ${meterColor}`;
      el.drawerThreatMeter.style.width = `${Math.min(100, Math.max(5, scoreVal))}%`;
    }
    if (el.drawerUncertainty) el.drawerUncertainty.textContent = Number(th.epistemic_uncertainty || 0).toFixed(2);
    if (el.drawerDomainsCount) {
      const n = (c.source_domains || []).length || 1;
      el.drawerDomainsCount.textContent = `${n} Outlet${n === 1 ? '' : 's'}`;
    }

    // Executive Brief
    if (el.drawerAiBadge) {
      el.drawerAiBadge.textContent = data.ai_enhanced
        ? `AI-Enhanced via ${(data.provider || '').toUpperCase()} (${data.model || ''})`
        : 'Deterministic Summary (Instant • 0 Tokens)';
    }
    const bluf = (ext.tactical_summary && ext.tactical_summary.bluf) || assess.tactical_bluf || '';
    const impact = (ext.tactical_summary && ext.tactical_summary.operational_impact) || assess.targeted_infrastructure_or_area || '';
    const ccir = ext.recommended_ccir || assess.recommended_ccir || '';
    if (el.drawerBluf) el.drawerBluf.textContent = bluf;
    if (el.drawerImpact) el.drawerImpact.textContent = impact;
    if (el.drawerCcir) el.drawerCcir.textContent = ccir;

    // Situation Escalation Bars
    if (el.drawerAdversary) el.drawerAdversary.textContent = assess.primary_adversary || 'Global';
    if (el.drawerTrajectory) {
      const traj = assess.escalation_trajectory || 'STABLE';
      el.drawerTrajectory.textContent = traj;
      el.drawerTrajectory.className = traj === 'ESCALATING' ? 'text-red' : 'text-amber';
    }
    const b = assess.state_belief_vector || {};
    const s0 = Math.round((b.BASELINE_ACTIVITY || 0) * 100);
    const s1 = Math.round((b.EMERGING_SIGNAL || 0) * 100);
    const s2 = Math.round((b.ELEVATED_DISRUPTION || 0) * 100);
    const s3 = Math.round((b.CRITICAL_INCIDENT || 0) * 100);
    if (el.probBarS0) el.probBarS0.style.width = `${s0}%`;
    if (el.probValS0) el.probValS0.textContent = `${s0}%`;
    if (el.probBarS1) el.probBarS1.style.width = `${s1}%`;
    if (el.probValS1) el.probValS1.textContent = `${s1}%`;
    if (el.probBarS2) el.probBarS2.style.width = `${s2}%`;
    if (el.probValS2) el.probValS2.textContent = `${s2}%`;
    if (el.probBarS3) el.probBarS3.style.width = `${s3}%`;
    if (el.probValS3) el.probValS3.textContent = `${s3}%`;

    // XAI Bars
    if (el.drawerXaiBars) {
      const attrs = xai.attributions || [];
      el.drawerXaiBars.innerHTML = attrs
        .map((item) => {
          const pct = Math.max(4, Math.min(100, Math.round(Number(item.percentage_contribution || 0))));
          const pts = Number(item.contribution_points || 0);
          return `
            <div class="xai-bar-item">
              <div class="xai-bar-label-row">
                <span class="xai-bar-name">${escapeHtml(item.description || item.feature_name)}</span>
                <span class="xai-bar-pts">${pts >= 0 ? '+' : ''}${pts.toFixed(1)} pts (${pct}%)</span>
              </div>
              <div class="xai-bar-track"><div class="xai-bar-fill" style="width:${pct}%;"></div></div>
            </div>
          `;
        })
        .join('');
    }
    if (el.drawerCounterfactual) {
      el.drawerCounterfactual.textContent = xai.counterfactual_insight || '';
    }

    // Nearby Strategic Infrastructure
    if (el.drawerContactsList) {
      const infra = c.correlated_vessel_tracks || [];
      if (infra.length === 0) {
        el.drawerContactsList.innerHTML =
          '<div style="font-size:0.75rem; color:#8b9bb4; font-style:italic;">No major chokepoints or subsea fiber corridors within 450 km.</div>';
      } else {
        el.drawerContactsList.innerHTML = infra
          .map(
            (t) => `
          <div class="contact-item-card">
            <div class="contact-name-row">
              <span>${escapeHtml(t.vessel_name)}</span>
              <span style="color:#00f0ff; font-size:10px;">${escapeHtml(t.vessel_type)}</span>
            </div>
            <div class="contact-detail">
              Distance: <strong>${Number(t.spatial_distance_km || 0).toFixed(0)} km</strong> |
              Region: <strong>${escapeHtml(formatLabel(t.flag_country))}</strong>
            </div>
            <div class="contact-detail">${escapeHtml(t.summary || '')}</div>
          </div>
        `
          )
          .join('');
      }
    }

    // Source Provenance Links
    if (el.drawerSourcesList) {
      const events = c.member_events || [];
      if (events.length === 0) {
        el.drawerSourcesList.innerHTML = '<li style="font-size:0.75rem; color:#8b9bb4;">No external source URLs recorded.</li>';
      } else {
        el.drawerSourcesList.innerHTML = events
          .map(
            (ev) => `
          <li>
            <a href="${escapeHtml(ev.url || '#')}" target="_blank" rel="noopener noreferrer" class="source-item-link">
              <span><strong>[${escapeHtml(ev.domain)}]</strong> ${escapeHtml(ev.title)}</span>
            </a>
          </li>
        `
          )
          .join('');
      }
    }
  }

  async function handleEnhanceWithAI() {
    if (!state.activeClusterId || !el.btnEnhanceAi) return;
    const orig = el.btnEnhanceAi.innerHTML;
    el.btnEnhanceAi.disabled = true;
    el.btnEnhanceAi.textContent = 'SYNTHESIZING...';

    try {
      const res = await fetch(`/api/intel/${encodeURIComponent(state.activeClusterId)}/synthesize`, {
        method: 'POST',
        headers: getAIRequestHeaders(),
      });
      const data = await res.json();
      if (!data.ok) {
        if (el.drawerAiBadge) {
          el.drawerAiBadge.textContent = data.error || 'AI provider not configured — click AI pill in header.';
          el.drawerAiBadge.style.color = '#ffb703';
        }
        return;
      }

      const ext = data.extraction || {};
      if (el.drawerAiBadge) {
        el.drawerAiBadge.textContent = `AI-Enhanced via ${(data.provider || '').toUpperCase()} (${data.model || ''})`;
        el.drawerAiBadge.style.color = '#00ff88';
      }
      if (ext.tactical_summary) {
        if (el.drawerBluf && ext.tactical_summary.bluf) el.drawerBluf.textContent = ext.tactical_summary.bluf;
        if (el.drawerImpact && ext.tactical_summary.operational_impact) {
          el.drawerImpact.textContent = ext.tactical_summary.operational_impact;
        }
      }
      if (el.drawerCcir && ext.recommended_ccir) el.drawerCcir.textContent = ext.recommended_ccir;
    } catch (err) {
      if (el.drawerAiBadge) el.drawerAiBadge.textContent = `AI Synthesis failed: ${err.message}`;
    } finally {
      el.btnEnhanceAi.disabled = false;
      el.btnEnhanceAi.innerHTML = orig;
    }
  }

  async function handleAskAIAnalyst(evt) {
    evt.preventDefault();
    if (!state.activeClusterId || !el.aiQaInput || !el.aiQaResponse) return;
    const question = el.aiQaInput.value.trim();
    if (!question) return;

    el.aiQaResponse.classList.remove('hidden');
    el.aiQaResponse.textContent = `Consulting ${state.aiConfig.provider.toUpperCase()} (${state.aiConfig.model})...`;
    if (el.btnAskAi) el.btnAskAi.disabled = true;

    try {
      const res = await fetch(`/api/intel/${encodeURIComponent(state.activeClusterId)}/ask`, {
        method: 'POST',
        headers: getAIRequestHeaders(),
        body: JSON.stringify({ question }),
      });
      const data = await res.json();
      const tag = `[${(data.provider || 'AI').toUpperCase()} • ${data.model || ''}]\n`;
      el.aiQaResponse.textContent = tag + (data.answer || 'No response generated.');
    } catch (err) {
      el.aiQaResponse.textContent = `Error contacting AI Analyst: ${err.message}`;
    } finally {
      if (el.btnAskAi) el.btnAskAi.disabled = false;
    }
  }

  // -------------------------------------------------------------------------
  // 8. AI Provider Settings Modal (Ollama / OpenAI / Gemini / Claude)
  // -------------------------------------------------------------------------
  async function loadServerAIInfo() {
    try {
      const res = await fetch('/api/settings/ai');
      if (res.ok) {
        state.serverAiInfo = await res.json();
      }
    } catch (_) {}
    updateAIHeaderPill();
  }

  function updateAIHeaderPill() {
    const cfg = state.aiConfig;
    if (el.aiProviderLabel) {
      el.aiProviderLabel.textContent = `${(cfg.provider || 'ollama').toUpperCase()} • ${(cfg.model || 'mistral').toUpperCase()}`;
    }
    if (el.aiStatusDot) {
      const ready =
        cfg.provider === 'ollama'
          ? Boolean(state.serverAiInfo && state.serverAiInfo.ollama_available)
          : Boolean(cfg.apiKey);
      el.aiStatusDot.className = `pulse-dot ${ready ? 'green' : 'amber'}`;
    }
  }

  function syncSettingsModalFields(provider) {
    const info = state.serverAiInfo && state.serverAiInfo.providers && state.serverAiInfo.providers[provider];
    const isOllama = provider === 'ollama';
    const showBaseUrl = isOllama || provider === 'openai_compatible';

    if (el.aiApiKeyGroup) el.aiApiKeyGroup.classList.toggle('hidden', isOllama);
    if (el.aiBaseUrlGroup) el.aiBaseUrlGroup.classList.toggle('hidden', !showBaseUrl);

    if (info) {
      if (el.aiModelInput && !el.aiModelInput.dataset.userEdited) {
        el.aiModelInput.value = info.default_model || '';
      }
      if (el.aiBaseUrlInput && !el.aiBaseUrlInput.dataset.userEdited) {
        el.aiBaseUrlInput.value = info.default_base_url || '';
      }
    }

    if (el.ollamaModelsHint) {
      if (isOllama && state.serverAiInfo) {
        const models = state.serverAiInfo.ollama_models || [];
        el.ollamaModelsHint.textContent =
          models.length > 0
            ? `Detected local Ollama models: ${models.join(', ')}`
            : 'Local Ollama not detected on server — start Ollama or select OpenAI / Gemini / Claude.';
      } else {
        el.ollamaModelsHint.textContent = '';
      }
    }
  }

  function openAISettingsModal() {
    if (!el.aiSettingsModal) return;
    el.aiSettingsModal.classList.remove('hidden');
    if (el.aiTestResult) el.aiTestResult.classList.add('hidden');

    const cfg = state.aiConfig;
    if (el.aiProviderSelect) el.aiProviderSelect.value = cfg.provider || 'ollama';
    if (el.aiModelInput) {
      el.aiModelInput.value = cfg.model || 'mistral';
      el.aiModelInput.dataset.userEdited = 'true';
    }
    if (el.aiBaseUrlInput) {
      el.aiBaseUrlInput.value = cfg.baseUrl || '';
      el.aiBaseUrlInput.dataset.userEdited = 'true';
    }
    if (el.aiApiKeyInput) el.aiApiKeyInput.value = cfg.apiKey || '';
    if (el.aiEraseOnClose) el.aiEraseOnClose.checked = cfg.eraseOnClose !== false;

    syncSettingsModalFields(cfg.provider || 'ollama');
  }

  function closeAISettingsModal() {
    if (el.aiSettingsModal) el.aiSettingsModal.classList.add('hidden');
  }

  function readModalAIConfig() {
    return {
      provider: el.aiProviderSelect ? el.aiProviderSelect.value : 'ollama',
      model: el.aiModelInput ? el.aiModelInput.value.trim() : 'mistral',
      baseUrl: el.aiBaseUrlInput ? el.aiBaseUrlInput.value.trim() : '',
      apiKey: el.aiApiKeyInput ? el.aiApiKeyInput.value.trim() : '',
      eraseOnClose: el.aiEraseOnClose ? el.aiEraseOnClose.checked : true,
    };
  }

  async function handleTestAIConnection() {
    if (!el.aiTestResult) return;
    const cfg = readModalAIConfig();
    el.aiTestResult.className = 'ai-test-banner';
    el.aiTestResult.textContent = `Testing connection to ${cfg.provider.toUpperCase()} (${cfg.model})...`;

    const headers = {
      'Content-Type': 'application/json',
      'X-LLM-Provider': cfg.provider,
      'X-LLM-Model': cfg.model,
    };
    if (cfg.apiKey) headers['X-LLM-Api-Key'] = cfg.apiKey;
    if (cfg.baseUrl) headers['X-LLM-Base-Url'] = cfg.baseUrl;

    try {
      const res = await fetch('/api/settings/ai/test', { method: 'POST', headers });
      const data = await res.json();
      el.aiTestResult.className = `ai-test-banner ${data.ok ? 'ok' : 'err'}`;
      el.aiTestResult.textContent = `${data.message}${data.latency_ms ? ` (${data.latency_ms} ms)` : ''}`;
    } catch (err) {
      el.aiTestResult.className = 'ai-test-banner err';
      el.aiTestResult.textContent = `Test failed: ${err.message}`;
    }
  }

  // -------------------------------------------------------------------------
  // 9. Intelligence Digest Export Modal
  // -------------------------------------------------------------------------
  async function loadDigestMarkdown(usePinned = false) {
    if (el.intsumPre) el.intsumPre.textContent = 'Compiling OpenSight Intelligence Digest...';
    if (el.btnDigestTop) el.btnDigestTop.classList.toggle('active', !usePinned);
    if (el.btnDigestPinned) el.btnDigestPinned.classList.toggle('active', usePinned);

    const body = usePinned
      ? { cluster_ids: state.pinnedClusters.map((c) => c.cluster_id) }
      : {};

    try {
      const res = await fetch('/api/brief/export?top_n=5', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      if (el.intsumPre) el.intsumPre.textContent = data.markdown_content || 'No clusters available for export.';
    } catch (err) {
      if (el.intsumPre) el.intsumPre.textContent = `Error exporting digest: ${err.message}`;
    }
  }

  function openDigestModal() {
    if (el.intsumModal) el.intsumModal.classList.remove('hidden');
    loadDigestMarkdown(state.activeTab === 'PINNED' && state.pinnedClusters.length > 0);
  }

  function closeDigestModal() {
    if (el.intsumModal) el.intsumModal.classList.add('hidden');
  }

  // -------------------------------------------------------------------------
  // 10. Search, Filters & Event Binding
  // -------------------------------------------------------------------------
  function requestUserLocation(isManualClick = false) {
    if (!navigator.geolocation) {
      if (isManualClick) alert('Geolocation is not supported by your browser.');
      return;
    }

    navigator.geolocation.getCurrentPosition(
      (pos) => {
        const lat = pos.coords.latitude;
        const lon = pos.coords.longitude;
        state.userLocation = { lat, lon };

        if (state.map) {
          if (state.userLocationMarker) {
            state.map.removeLayer(state.userLocationMarker);
          }
          const locIcon = L.divIcon({
            className: 'user-loc-wrap',
            html: '<div class="user-loc-pulse"></div>',
            iconSize: [14, 14],
            iconAnchor: [7, 7],
          });
          state.userLocationMarker = L.marker([lat, lon], { icon: locIcon, zIndexOffset: 2000 })
            .bindTooltip('Your Current Location', { direction: 'top', offset: [0, -10] })
            .addTo(state.map);

          state.map.flyTo([lat, lon], 5, { duration: 1.0 });
        }
      },
      (err) => {
        if (isManualClick) {
          alert(`Unable to access location: ${err.message}`);
        }
      },
      { enableHighAccuracy: false, timeout: 8000, maximumAge: 300000 }
    );
  }

  function runOmniboxSearch(queryStr) {
    state.query = (queryStr || '').trim();
    state.hasUserSearched = true;
    if (el.omniboxInput) el.omniboxInput.value = state.query;
    if (el.btnClearSearch) el.btnClearSearch.classList.toggle('hidden', !state.query);
    state.activeTab = 'LIVE';
    updateSidebarTabStyles();
    loadIntel(false);
  }

  function updateSidebarTabStyles() {
    if (el.tabLiveFeed) el.tabLiveFeed.classList.toggle('active', state.activeTab === 'LIVE');
    if (el.tabPinnedLeads) el.tabPinnedLeads.classList.toggle('active', state.activeTab === 'PINNED');
  }

  function bindEventListeners() {
    if (el.searchForm) {
      el.searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        runOmniboxSearch(el.omniboxInput ? el.omniboxInput.value : '');
      });
    }
    if (el.omniboxInput) {
      el.omniboxInput.addEventListener('input', () => {
        if (el.btnClearSearch) el.btnClearSearch.classList.toggle('hidden', !el.omniboxInput.value);
      });
    }
    if (el.btnClearSearch) {
      el.btnClearSearch.addEventListener('click', () => {
        state.query = '';
        state.hasUserSearched = false;
        state.clusters = [];
        if (el.omniboxInput) el.omniboxInput.value = '';
        el.btnClearSearch.classList.add('hidden');
        if (state.layers.clusters) state.layers.clusters.clearLayers();
        if (el.clusterCountBadge) el.clusterCountBadge.textContent = '0';
        if (el.chipClusters) el.chipClusters.textContent = '0';
        renderCurrentSidebarTab();
      });
    }

    if (el.timeframeSelect) {
      el.timeframeSelect.addEventListener('change', (e) => {
        state.hoursBack = parseInt(e.target.value, 10) || 72;
        if (state.hasUserSearched) loadIntel(false);
      });
    }

    if (el.regionSelect) {
      el.regionSelect.addEventListener('change', (e) => {
        state.selectedRegion = e.target.value;
        const vp = REGION_VIEWPORTS[state.selectedRegion];
        if (vp && state.map) state.map.flyTo(vp.center, vp.zoom, { duration: 1.0 });
        if (state.hasUserSearched) loadIntel(false);
      });
    }

    if (el.strictOsintCheckbox) {
      el.strictOsintCheckbox.addEventListener('change', (e) => {
        state.strictOsint = e.target.checked;
        if (el.strictOsintLabel) el.strictOsintLabel.classList.toggle('active', state.strictOsint);
        if (state.hasUserSearched) loadIntel(false);
      });
    }

    if (el.domainChips) {
      el.domainChips.querySelectorAll('button.domain-chip').forEach((chip) => {
        chip.addEventListener('click', () => {
          state.selectedDomain = chip.getAttribute('data-domain') || 'ALL';
          el.domainChips.querySelectorAll('button.domain-chip').forEach((c) => c.classList.remove('active'));
          chip.classList.add('active');
          if (state.hasUserSearched) loadIntel(false);
        });
      });
    }

    if (el.modeCheckbox) {
      el.modeCheckbox.addEventListener('change', (e) => {
        state.isOnline = e.target.checked;
        if (el.modeLabel) {
          el.modeLabel.textContent = state.isOnline ? 'LIVE' : 'DEMO';
          el.modeLabel.style.color = state.isOnline ? '#00ff88' : '#ffb703';
        }
        if (state.hasUserSearched || !state.isOnline) {
          state.hasUserSearched = true;
          loadIntel(false);
        }
      });
    }

    if (el.btnMyLocation) {
      el.btnMyLocation.addEventListener('click', () => requestUserLocation(true));
    }

    if (el.btnToggleSidebar && el.clustersSidebar) {
      el.btnToggleSidebar.addEventListener('click', () => {
        const isCollapsed = el.clustersSidebar.classList.toggle('collapsed');
        if (el.toggleSidebarLabel) {
          el.toggleSidebarLabel.textContent = isCollapsed ? 'SHOW FEED' : 'FOCUS MAP';
        }
        el.btnToggleSidebar.title = isCollapsed
          ? 'Show Live Feed & Pinned Leads panel'
          : 'Hide feed panel to focus on the world map';
        setTimeout(() => {
          if (state.map) state.map.invalidateSize();
        }, 270);
      });
    }

    if (el.btnRefresh) {
      el.btnRefresh.addEventListener('click', () => {
        state.hasUserSearched = true;
        loadIntel(true);
      });
    }

    if (el.tabLiveFeed) {
      el.tabLiveFeed.addEventListener('click', () => {
        state.activeTab = 'LIVE';
        updateSidebarTabStyles();
        renderCurrentSidebarTab();
      });
    }
    if (el.tabPinnedLeads) {
      el.tabPinnedLeads.addEventListener('click', () => {
        state.activeTab = 'PINNED';
        updateSidebarTabStyles();
        renderCurrentSidebarTab();
      });
    }

    // Drawer Controls
    if (el.btnCloseDrawer) el.btnCloseDrawer.addEventListener('click', closeDossierDrawer);
    if (el.inspectorOverlay) el.inspectorOverlay.addEventListener('click', closeDossierDrawer);
    if (el.btnDrawerPin) {
      el.btnDrawerPin.addEventListener('click', () => {
        const found =
          state.clusters.find((x) => x.cluster_id === state.activeClusterId) ||
          state.pinnedClusters.find((x) => x.cluster_id === state.activeClusterId);
        if (found) togglePinCluster(found);
      });
    }
    if (el.btnEnhanceAi) el.btnEnhanceAi.addEventListener('click', handleEnhanceWithAI);
    if (el.aiQaForm) el.aiQaForm.addEventListener('submit', handleAskAIAnalyst);

    // AI Settings Modal
    if (el.btnAiSettings) el.btnAiSettings.addEventListener('click', openAISettingsModal);
    if (el.btnCloseAiSettings) el.btnCloseAiSettings.addEventListener('click', closeAISettingsModal);
    if (el.aiProviderSelect) {
      el.aiProviderSelect.addEventListener('change', (e) => {
        if (el.aiModelInput) delete el.aiModelInput.dataset.userEdited;
        if (el.aiBaseUrlInput) delete el.aiBaseUrlInput.dataset.userEdited;
        syncSettingsModalFields(e.target.value);
      });
    }
    if (el.btnTestAi) el.btnTestAi.addEventListener('click', handleTestAIConnection);
    if (el.btnClearAiKey) {
      el.btnClearAiKey.addEventListener('click', () => {
        if (el.aiApiKeyInput) el.aiApiKeyInput.value = '';
        const cfg = readModalAIConfig();
        cfg.apiKey = '';
        saveAIConfig(cfg);
      });
    }
    if (el.btnSaveAi) {
      el.btnSaveAi.addEventListener('click', () => {
        saveAIConfig(readModalAIConfig());
        closeAISettingsModal();
      });
    }

    // Digest Modal
    if (el.btnExportIntsum) el.btnExportIntsum.addEventListener('click', openDigestModal);
    if (el.btnCloseIntsum) el.btnCloseIntsum.addEventListener('click', closeDigestModal);
    if (el.btnDigestTop) el.btnDigestTop.addEventListener('click', () => loadDigestMarkdown(false));
    if (el.btnDigestPinned) el.btnDigestPinned.addEventListener('click', () => loadDigestMarkdown(true));
    if (el.btnCopyIntsum) {
      el.btnCopyIntsum.addEventListener('click', () => {
        navigator.clipboard.writeText(el.intsumPre ? el.intsumPre.textContent : '');
        el.btnCopyIntsum.textContent = 'COPIED!';
        setTimeout(() => (el.btnCopyIntsum.textContent = 'COPY MARKDOWN'), 1800);
      });
    }
    if (el.btnDownloadIntsum) {
      el.btnDownloadIntsum.addEventListener('click', () => {
        const text = el.intsumPre ? el.intsumPre.textContent : '';
        const blob = new Blob([text], { type: 'text/markdown;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `OpenSight_OSINT_Digest_${new Date().toISOString().slice(0, 10)}.md`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
      });
    }

    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape') {
        closeDossierDrawer();
        closeAISettingsModal();
        closeDigestModal();
      }
    });
  }

  function formatLabel(code) {
    if (!code) return 'Global';
    return String(code)
      .toLowerCase()
      .split('_')
      .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
      .join(' ');
  }

  function escapeHtml(str) {
    if (str === null || str === undefined) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  // -------------------------------------------------------------------------
  // Entry Point
  // -------------------------------------------------------------------------
  document.addEventListener('DOMContentLoaded', () => {
    initMap();
    bindEventListeners();
    savePinnedLeads();
    loadServerAIInfo();
    loadInfrastructureLayers();
    renderCurrentSidebarTab();
    requestUserLocation(false);
  });
})();

/**
 * main.js — PEC Reactor Digital Twin Dashboard
 * Entry point: Three.js scene, controls, metrics, particle sync.
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ReactorModel } from './reactor.js';
import { ParticleSystem } from './particles.js';
import { JVCurve } from './jv-curve.js';

// ===================================================================
// Global state
// ===================================================================
let scene, camera, renderer, controls, reactorModel;
let particleSystem = null;
let jvCurve = null;
let reactorData = null;
let axesHelper = null;
let clock = new THREE.Clock();
let currentView = 'full';
let dirLight = null;  // Global so irradiance can control it

// ===================================================================
// Three.js Scene Setup
// ===================================================================
function initScene() {
  const canvas = document.getElementById('viewport-canvas');
  const container = document.getElementById('viewport-container');

  scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0a0a1a);
  scene.fog = new THREE.FogExp2(0x0a0a1a, 0.08);

  const aspect = container.clientWidth / container.clientHeight;
  camera = new THREE.PerspectiveCamera(45, aspect, 0.1, 100);
  camera.position.set(5, 4, 6);
  camera.lookAt(0, 0, 0);

  renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    alpha: false,
    powerPreference: 'default',
    preserveDrawingBuffer: true,
  });
  renderer.setSize(container.clientWidth, container.clientHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.2;

  controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.8;
  controls.zoomSpeed = 1.0;
  controls.minDistance = 2;
  controls.maxDistance = 20;
  controls.target.set(0, 0, 0);

  // Lighting
  scene.add(new THREE.AmbientLight(0x404060, 0.6));
  dirLight = new THREE.DirectionalLight(0xffffff, 1.2);
  dirLight.position.set(5, 8, 5);
  dirLight.castShadow = true;
  scene.add(dirLight);
  const fillLight = new THREE.DirectionalLight(0x4488ff, 0.3);
  fillLight.position.set(-3, 2, -4);
  scene.add(fillLight);

  const gridHelper = new THREE.GridHelper(10, 20, 0x222244, 0x151530);
  gridHelper.position.y = -2;
  scene.add(gridHelper);

  axesHelper = new THREE.AxesHelper(2);
  axesHelper.position.set(-3, -2, -3);
  scene.add(axesHelper);

  window.addEventListener('resize', onResize);
}

function onResize() {
  const container = document.getElementById('viewport-container');
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(container.clientWidth, container.clientHeight);
}

// ===================================================================
// Data + Model Loading
// ===================================================================
async function loadData() {
  const response = await fetch('/data/reactor_data.json');
  reactorData = await response.json();
  console.log('Reactor data loaded:', Object.keys(reactorData));
}

async function loadModels() {
  reactorModel = new ReactorModel(scene);
  await reactorModel.loadAll();
  console.log('3D models loaded');
}

// ===================================================================
// Particle System — reinit with current view bounds
// ===================================================================
function initOrUpdateParticles() {
  const bounds = reactorModel.getWorldBounds(currentView);
  if (!bounds) return;

  const flowRate = parseFloat(document.getElementById('slider-flowrate')?.value || 1.0);
  const height_mm = parseFloat(document.getElementById('slider-height')?.value || 1.0);

  // Remove old particles from scene
  if (particleSystem && particleSystem.particles) {
    scene.remove(particleSystem.particles);
    particleSystem.particles.geometry.dispose();
    particleSystem.particles.material.dispose();
  }

  // Pass FEniCSx velocity field if available
  const vf = reactorData?.velocity_field || null;

  const count = parseInt(document.getElementById('slider-particle-count')?.value || 4000);
  const speed = parseFloat(document.getElementById('slider-particle-speed')?.value || 3.0);

  particleSystem = new ParticleSystem(scene, {
    count: count,
    speedMultiplier: speed,
    bounds: bounds,
    flowRate: flowRate * 1e-6,
    channelHeightReal: height_mm / 1000,
    velocityField: vf,
  });

  // Respect particle toggle
  const toggle = document.getElementById('toggle-particles');
  if (toggle && !toggle.checked) {
    particleSystem.setVisible(false);
  }

  console.log(`Particles reinit for view '${currentView}', bounds:`,
    bounds.min.toArray().map(v => v.toFixed(2)),
    bounds.max.toArray().map(v => v.toFixed(2)));
}

/**
 * Update visual scene effects based on current slider values.
 */
function updateVisualEffects() {
  const irradiance = parseFloat(document.getElementById('slider-irradiance')?.value || 1);
  const jop = parseFloat(document.getElementById('gauge-jop')?.textContent || 0);

  // Scale scene light intensity with irradiance (subtle)
  if (dirLight) {
    dirLight.intensity = 0.8 + 0.4 * Math.min(irradiance / 10, 3);
  }

  // Electrode glow: change model emissive based on J_op
  if (reactorModel) {
    const glowIntensity = Math.min(1, jop / 5);
    const models = reactorModel.models;
    Object.values(models).forEach(model => {
      model.traverse(child => {
        if (child.isMesh && child.material) {
          child.material.emissive = child.material.emissive || new THREE.Color();
          child.material.emissive.setHSL(0.55, 0.8, glowIntensity * 0.15);
          child.material.emissiveIntensity = glowIntensity * 0.5;
        }
      });
    });
  }
}

// ===================================================================
// Control Wiring
// ===================================================================
function wireControls() {
  // Slider value display + updateMetrics
  const sliders = [
    { id: 'slider-voltage',    valId: 'val-voltage',    fmt: v => `${parseFloat(v).toFixed(2)} V` },
    { id: 'slider-flowrate',   valId: 'val-flowrate',   fmt: v => `${parseFloat(v).toFixed(1)} mL/s` },
    { id: 'slider-irradiance', valId: 'val-irradiance', fmt: v => `${parseInt(v)} sun${v > 1 ? 's' : ''}` },
    { id: 'slider-height',     valId: 'val-height',     fmt: v => `${parseFloat(v).toFixed(1)} mm` },
    { id: 'slider-temp',       valId: 'val-temp',       fmt: v => `${parseInt(v)} °C` },
    { id: 'slider-indium',     valId: 'val-indium',     fmt: v => parseFloat(v).toFixed(2) },
  ];

  sliders.forEach(({ id, valId, fmt }) => {
    const slider = document.getElementById(id);
    const valEl = document.getElementById(valId);
    if (!slider || !valEl) return;

    slider.addEventListener('input', () => {
      valEl.textContent = fmt(slider.value);
      updateMetrics();

      // Update particle velocity when flow/height changes
      if ((id === 'slider-flowrate' || id === 'slider-height') && particleSystem) {
        const flowRate = parseFloat(document.getElementById('slider-flowrate').value);
        const height_mm = parseFloat(document.getElementById('slider-height').value);
        particleSystem.setFlowRate(flowRate * 1e-6);
        particleSystem.setChannelHeight(height_mm / 1000);
      }
    });
  });

  // View buttons — switch model AND reinit particles to match bounds
  document.querySelectorAll('.view-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.view-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentView = btn.dataset.view;
      if (reactorModel) {
        reactorModel.setView(currentView);
        initOrUpdateParticles();
      }
    });
  });

  // Toggles
  document.getElementById('toggle-wireframe')?.addEventListener('change', (e) => {
    if (reactorModel) reactorModel.setWireframe(e.target.checked);
  });

  document.getElementById('toggle-particles')?.addEventListener('change', (e) => {
    if (particleSystem) particleSystem.setVisible(e.target.checked);
  });

  document.getElementById('toggle-axes')?.addEventListener('change', (e) => {
    if (axesHelper) axesHelper.visible = e.target.checked;
  });

  // Particle count slider
  const particleCountSlider = document.getElementById('slider-particle-count');
  if (particleCountSlider) {
    particleCountSlider.addEventListener('input', () => {
      const count = parseInt(particleCountSlider.value);
      document.getElementById('val-particle-count').textContent = count;
      if (particleSystem) particleSystem.setCount(count);
    });
  }

  // Particle speed slider
  const particleSpeedSlider = document.getElementById('slider-particle-speed');
  if (particleSpeedSlider) {
    particleSpeedSlider.addEventListener('input', () => {
      const speed = parseFloat(particleSpeedSlider.value);
      document.getElementById('val-particle-speed').textContent = `${speed.toFixed(1)}×`;
      if (particleSystem) particleSystem.setSpeedMultiplier(speed);
    });
  }

  // Slab opacity slider
  const opacitySlider = document.getElementById('slider-opacity');
  if (opacitySlider) {
    opacitySlider.addEventListener('input', () => {
      const opacity = parseInt(opacitySlider.value) / 100;
      document.getElementById('val-opacity').textContent = `${parseInt(opacitySlider.value)}%`;
      if (reactorModel) reactorModel.setOpacity(opacity);
    });
  }

  // Presets — set all sliders and trigger updates
  const presets = {
    optimal:  { voltage: 1.65, flowrate: 1.0, irradiance: 1, height: 1.0, temp: 25, indium: 0.20 },
    kenya:    { voltage: 1.80, flowrate: 1.0, irradiance: 1, height: 1.0, temp: 30, indium: 0.20 },
    lowlight: { voltage: 1.80, flowrate: 0.5, irradiance: 1, height: 1.0, temp: 20, indium: 0.25 },
  };

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const preset = presets[btn.dataset.preset];
      if (!preset) return;
      setSlider('slider-voltage', preset.voltage);
      setSlider('slider-flowrate', preset.flowrate);
      setSlider('slider-irradiance', preset.irradiance);
      setSlider('slider-height', preset.height);
      setSlider('slider-temp', preset.temp);
      setSlider('slider-indium', preset.indium);
      // Final update after all sliders set
      updateMetrics();
      if (particleSystem) {
        particleSystem.setFlowRate(preset.flowrate * 1e-6);
        particleSystem.setChannelHeight(preset.height / 1000);
      }
    });
  });

  // Screenshot
  document.getElementById('btn-screenshot')?.addEventListener('click', takeScreenshot);

  // Fullscreen
  document.getElementById('btn-fullscreen')?.addEventListener('click', () => {
    const el = document.getElementById('viewport-container');
    if (document.fullscreenElement) {
      document.exitFullscreen();
    } else {
      el.requestFullscreen();
    }
  });

  // Keyboard shortcuts
  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'INPUT') return; // Don't capture when typing
    if (e.key === 'r' || e.key === 'R') resetCamera();
    if (e.key === 'f' || e.key === 'F') document.getElementById('btn-fullscreen')?.click();
    if (e.key === 's' || e.key === 'S') takeScreenshot();
  });
}

function setSlider(id, value) {
  const slider = document.getElementById(id);
  if (!slider) return;
  slider.value = value;
  slider.dispatchEvent(new Event('input'));
}

function resetCamera() {
  camera.position.set(5, 4, 6);
  controls.target.set(0, 0, 0);
  controls.update();
}

function takeScreenshot() {
  renderer.render(scene, camera);
  const link = document.createElement('a');
  link.download = `pec_reactor_${Date.now()}.png`;
  link.href = renderer.domElement.toDataURL('image/png');
  link.click();
}

// ===================================================================
// Metrics Update — uses ALL pre-computed sweep data
// ===================================================================
function updateMetrics() {
  if (!reactorData) return;

  const voltage = parseFloat(document.getElementById('slider-voltage')?.value || 1.8);
  const flowRate = parseFloat(document.getElementById('slider-flowrate')?.value || 1.0);
  const irradiance = parseFloat(document.getElementById('slider-irradiance')?.value || 1);
  const height_mm = parseFloat(document.getElementById('slider-height')?.value || 1.0);
  const temp_C = parseFloat(document.getElementById('slider-temp')?.value || 25);
  const indium = parseFloat(document.getElementById('slider-indium')?.value || 0.20);

  // --- Voltage sweep lookup (baseline at 1 sun, x=0.20) ---
  const vSweep = reactorData.voltage_sweep;
  const vIdx = findNearest(vSweep.voltages, voltage);
  let sth = vSweep.STH[vIdx];
  let etaF = vSweep.eta_F[vIdx];
  let jop = vSweep.J_op[vIdx];

  // --- Irradiance correction (from irradiance sweep) ---
  const iSweep = reactorData.irradiance_sweep;
  if (iSweep && irradiance !== 1) {
    const iIdx = findNearest(iSweep.suns, irradiance);
    // Scale STH and J_op by ratio vs 1-sun baseline
    const sth_1sun = iSweep.STH[0] || 0.0445;
    const sth_at_irr = iSweep.STH[iIdx];
    const scale = sth_1sun > 0 ? sth_at_irr / sth_1sun : 1;
    sth *= scale;

    const jop_1sun = iSweep.J_op[0] || 2.92;
    const jop_at_irr = iSweep.J_op[iIdx];
    const jScale = jop_1sun > 0 ? jop_at_irr / jop_1sun : 1;
    jop *= jScale;
  }

  // --- Indium fraction correction ---
  const xSweep = reactorData.indium_sweep;
  if (xSweep && Math.abs(indium - 0.20) > 0.005) {
    const xIdx = findNearest(xSweep.x_indium, indium);
    const xRef = findNearest(xSweep.x_indium, 0.20);
    const sth_ref = xSweep.STH[xRef] || 0.0445;
    const sth_at_x = xSweep.STH[xIdx];
    if (sth_ref > 0) {
      sth *= sth_at_x / sth_ref;
    }
  }

  // --- Temperature correction (Arrhenius-like, ±2%/°C) ---
  const T_ref = 25;
  const tempFactor = 1 + 0.02 * (temp_C - T_ref);
  jop *= Math.max(0.5, tempFactor);

  // Update gauge values with animation
  animateValue('gauge-sth', sth, 4);
  animateValue('gauge-eta', etaF, 2);
  animateValue('gauge-jop', jop, 2);

  // Update bars
  setBarWidth('bar-sth', sth / 0.05 * 100);
  setBarWidth('bar-eta', etaF);
  setBarWidth('bar-jop', jop / 8 * 100);

  // Sync J-V chart marker
  if (jvCurve) jvCurve.setVoltage(voltage);

  // --- Computed readouts ---
  const height_m = height_mm / 1000;
  const width_m = 0.01;
  const Q = flowRate * 1e-6;
  const u_avg = Q / (width_m * height_m);
  const u_max = 1.5 * u_avg;
  const Re = 1025 * u_avg * height_m / 1.08e-3;

  // Bandgap from indium fraction (Vegard + bowing)
  const E_g_GaN = 3.4, E_g_InN = 0.7, b = 1.43;
  const bandgap = indium * E_g_InN + (1 - indium) * E_g_GaN - b * indium * (1 - indium);
  const lambda_nm = 1240 / bandgap;

  // H2 production rate
  const H2_mol_per_s = (jop * 10) * 1e-4 / (2 * 96485);
  const H2_mg_per_hr = H2_mol_per_s * 2.016 * 1e3 * 3600;

  document.getElementById('readout-re').textContent = Re.toFixed(1);
  document.getElementById('readout-umax').textContent = `${(u_max * 1e3).toFixed(0)} mm/s`;
  document.getElementById('readout-bandgap').textContent = `${bandgap.toFixed(2)} eV`;
  document.getElementById('readout-lambda').textContent = `${lambda_nm.toFixed(0)} nm`;
  document.getElementById('readout-h2').textContent = `${H2_mg_per_hr.toFixed(2)} mg/hr`;

  // Update visual scene effects (lighting, glow)
  updateVisualEffects();
}

function findNearest(arr, target) {
  let minDist = Infinity, idx = 0;
  for (let i = 0; i < arr.length; i++) {
    const dist = Math.abs(arr[i] - target);
    if (dist < minDist) { minDist = dist; idx = i; }
  }
  return idx;
}

function animateValue(elementId, target, decimals) {
  const el = document.getElementById(elementId);
  if (!el) return;
  const current = parseFloat(el.textContent) || 0;
  const diff = target - current;
  const steps = 15;
  let step = 0;
  function tick() {
    step++;
    const eased = 1 - Math.pow(1 - step / steps, 3);
    el.textContent = (current + diff * eased).toFixed(decimals);
    if (step < steps) requestAnimationFrame(tick);
  }
  tick();
}

function setBarWidth(barId, percent) {
  const bar = document.getElementById(barId);
  if (bar) bar.style.width = `${Math.min(100, Math.max(0, percent))}%`;
}

// ===================================================================
// Render Loop
// ===================================================================
function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  controls.update();
  if (particleSystem) particleSystem.update(dt);
  renderer.render(scene, camera);
}

// ===================================================================
// Init
// ===================================================================
async function init() {
  initScene();
  wireControls();

  try {
    await Promise.all([loadData(), loadModels()]);

    // Init particles using full model bounds
    initOrUpdateParticles();

    // Init J-V curve
    jvCurve = new JVCurve('jv-chart', reactorData.voltage_sweep, (voltage) => {
      const slider = document.getElementById('slider-voltage');
      if (slider) {
        slider.value = voltage;
        slider.dispatchEvent(new Event('input'));
      }
    });

    updateMetrics();

    // Hide loading overlay
    const loadingEl = document.getElementById('loading-overlay');
    if (loadingEl) loadingEl.classList.add('hidden');

    console.log('PEC Reactor Digital Twin ready');
  } catch (err) {
    console.error('Failed to load:', err);
    const loadingEl = document.getElementById('loading-overlay');
    if (loadingEl) {
      loadingEl.querySelector('p').textContent = `Error: ${err.message}`;
    }
  }

  animate();
}

init();

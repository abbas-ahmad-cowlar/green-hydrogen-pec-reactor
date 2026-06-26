/**
 * particles.js — GPU-accelerated particle flow system
 *
 * Two modes:
 *   1. FEniCSx mode: Samples from pre-computed 3D velocity field grid
 *   2. Fallback: Analytical Poiseuille profile
 *
 * Uses Three.js Points with custom ShaderMaterial for efficient
 * rendering of thousands of particles on integrated GPUs.
 */

import * as THREE from 'three';
import vertexShader from './shaders/particle.vert?raw';
import fragmentShader from './shaders/particle.frag?raw';

export class ParticleSystem {
  /**
   * @param {THREE.Scene} scene
   * @param {Object} opts
   * @param {number} opts.count - Number of particles
   * @param {number} opts.speedMultiplier - Visual speed scale
   * @param {THREE.Box3} opts.bounds - Bounding box from loaded glTF model
   * @param {Object} opts.velocityField - FEniCSx velocity grid data
   */
  constructor(scene, opts = {}) {
    this.scene = scene;
    this.count = opts.count || 2000;
    this.speedMultiplier = opts.speedMultiplier || 1.0;

    // Get bounds from loaded model
    if (opts.bounds) {
      const min = opts.bounds.min;
      const max = opts.bounds.max;
      const size = new THREE.Vector3();
      opts.bounds.getSize(size);
      const center = new THREE.Vector3();
      opts.bounds.getCenter(center);

      this.center = center;

      // Identify axes: longest = flow, next = width, shortest = height
      const dims = [
        { axis: 'x', size: size.x, min: min.x, max: max.x },
        { axis: 'y', size: size.y, min: min.y, max: max.y },
        { axis: 'z', size: size.z, min: min.z, max: max.z },
      ].sort((a, b) => b.size - a.size);

      this.flowAxis = dims[0];
      this.widthAxis = dims[1];
      this.heightAxis = dims[2];

      console.log(`Particle axes: flow=${this.flowAxis.axis}(${this.flowAxis.size.toFixed(2)}), ` +
        `width=${this.widthAxis.axis}(${this.widthAxis.size.toFixed(2)}), ` +
        `height=${this.heightAxis.axis}(${this.heightAxis.size.toFixed(2)})`);
    } else {
      this.center = new THREE.Vector3(0, 0, 0);
      this.flowAxis = { axis: 'x', size: 4, min: -2, max: 2 };
      this.widthAxis = { axis: 'y', size: 4, min: -2, max: 2 };
      this.heightAxis = { axis: 'z', size: 0.4, min: -0.2, max: 0.2 };
    }

    // FEniCSx velocity field (if available)
    this.velocityField = opts.velocityField || null;
    if (this.velocityField) {
      this._prepareVelocityLookup();
      console.log('Particles: using FEniCSx velocity field');
    } else {
      console.log('Particles: using analytical Poiseuille fallback');
    }

    // Physics
    this.H_real = opts.channelHeightReal || 0.001;
    this.W_real = opts.channelWidthReal || 0.01;
    this.flowRate = opts.flowRate || 1e-6;
    this._updateVelocity();

    this.particles = null;
    this.positions = null;
    this.speeds = null;
    this.material = null;
    this.visible = true;

    this._init();
  }

  _prepareVelocityLookup() {
    const vf = this.velocityField;
    this.vf_gx = vf.grid_x;
    this.vf_gy = vf.grid_y;
    this.vf_gz = vf.grid_z;
    this.vf_mag = vf.velocity_mag; // 3D array [nz][ny][nx]
    this.vf_bounds = vf.domain_bounds;
    this.vf_umax = vf.u_max_ms;

    // Precompute grid spacings
    this.vf_dx = this.vf_gx.length > 1 ? this.vf_gx[1] - this.vf_gx[0] : 1;
    this.vf_dy = this.vf_gy.length > 1 ? this.vf_gy[1] - this.vf_gy[0] : 1;
    this.vf_dz = this.vf_gz.length > 1 ? this.vf_gz[1] - this.vf_gz[0] : 1;
  }

  /**
   * Trilinear interpolation of velocity magnitude from FEniCSx grid.
   * Inputs are in REAL coordinates (meters).
   */
  _sampleVelocityField(x_real, y_real, z_real) {
    if (!this.vf_mag) return 0;

    const gx = this.vf_gx, gy = this.vf_gy, gz = this.vf_gz;

    // Clamp to grid bounds
    const x = Math.max(gx[0], Math.min(gx[gx.length - 1], x_real));
    const y = Math.max(gy[0], Math.min(gy[gy.length - 1], y_real));
    const z = Math.max(gz[0], Math.min(gz[gz.length - 1], z_real));

    // Find grid cell indices
    const ix = Math.min(gx.length - 2, Math.max(0,
      Math.floor((x - gx[0]) / this.vf_dx)));
    const iy = Math.min(gy.length - 2, Math.max(0,
      Math.floor((y - gy[0]) / this.vf_dy)));
    const iz = Math.min(gz.length - 2, Math.max(0,
      Math.floor((z - gz[0]) / this.vf_dz)));

    // Fractional position within cell [0, 1]
    const fx = (x - gx[ix]) / this.vf_dx;
    const fy = (y - gy[iy]) / this.vf_dy;
    const fz = (z - gz[iz]) / this.vf_dz;

    // Trilinear interpolation (8 corners)
    const c000 = this.vf_mag[iz][iy][ix];
    const c100 = this.vf_mag[iz][iy][ix + 1];
    const c010 = this.vf_mag[iz][iy + 1][ix];
    const c110 = this.vf_mag[iz][iy + 1][ix + 1];
    const c001 = this.vf_mag[iz + 1][iy][ix];
    const c101 = this.vf_mag[iz + 1][iy][ix + 1];
    const c011 = this.vf_mag[iz + 1][iy + 1][ix];
    const c111 = this.vf_mag[iz + 1][iy + 1][ix + 1];

    // Interpolate
    const c00 = c000 * (1 - fx) + c100 * fx;
    const c01 = c001 * (1 - fx) + c101 * fx;
    const c10 = c010 * (1 - fx) + c110 * fx;
    const c11 = c011 * (1 - fx) + c111 * fx;
    const c0 = c00 * (1 - fy) + c10 * fy;
    const c1 = c01 * (1 - fy) + c11 * fy;

    return c0 * (1 - fz) + c1 * fz;
  }

  _updateVelocity() {
    const u_avg = this.flowRate / (this.W_real * this.H_real);
    this.u_max_real = 1.5 * u_avg;
    this.worldScale = this.flowAxis.size / 0.01;
    this.u_max_world = this.u_max_real * this.worldScale;

    if (this.velocityField) {
      // Use the actual FEniCSx u_max for scaling
      this.u_max_world = this.vf_umax * this.worldScale;
    }
  }

  _getAxisIndex(axisName) {
    return axisName === 'x' ? 0 : axisName === 'y' ? 1 : 2;
  }

  _init() {
    const positions = new Float32Array(this.count * 3);
    const speeds = new Float32Array(this.count);

    const fi = this._getAxisIndex(this.flowAxis.axis);
    const wi = this._getAxisIndex(this.widthAxis.axis);
    const hi = this._getAxisIndex(this.heightAxis.axis);

    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;
      positions[i3 + fi] = this.flowAxis.min + Math.random() * this.flowAxis.size;
      positions[i3 + wi] = this.widthAxis.min + Math.random() * this.widthAxis.size;
      positions[i3 + hi] = this.heightAxis.min + Math.random() * this.heightAxis.size;
      speeds[i] = 0;
    }

    this.positions = positions;
    this.speeds = speeds;

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('a_speed', new THREE.BufferAttribute(speeds, 1));

    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      uniforms: {
        u_maxVelocity: { value: 1.0 },
        u_particleScale: { value: 8.0 },
        u_channelHeight: { value: this.heightAxis.size },
        u_channelWidth: { value: this.widthAxis.size },
      },
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });

    this.particles = new THREE.Points(geometry, this.material);
    this.scene.add(this.particles);
  }

  /**
   * Convert world-space position to real-space (meters) for field lookup.
   */
  _worldToReal(worldPos, axisInfo) {
    if (!this.vf_bounds) return 0;
    // Map from world coords to real domain coords
    const realAxis = axisInfo.axis;
    const realMin = this.vf_bounds[`${realAxis}_min`];
    const realMax = this.vf_bounds[`${realAxis}_max`];
    const t = (worldPos - axisInfo.min) / axisInfo.size;
    return realMin + t * (realMax - realMin);
  }

  update(dt) {
    if (!this.visible || !this.positions) return;

    const fi = this._getAxisIndex(this.flowAxis.axis);
    const wi = this._getAxisIndex(this.widthAxis.axis);
    const hi = this._getAxisIndex(this.heightAxis.axis);

    const useFEniCSx = !!this.velocityField;

    for (let i = 0; i < this.count; i++) {
      const i3 = i * 3;

      let flowPos = this.positions[i3 + fi];
      let widthPos = this.positions[i3 + wi];
      let heightPos = this.positions[i3 + hi];

      let speed;

      if (useFEniCSx) {
        // Convert world positions to real coordinates
        // Map flow/width/height axes to x/y/z in real space
        const vals = [0, 0, 0];
        vals[fi] = flowPos;
        vals[wi] = widthPos;
        vals[hi] = heightPos;

        // Convert each world axis to real coordinates
        const rx = this._worldToReal(vals[0],
          fi === 0 ? this.flowAxis : wi === 0 ? this.widthAxis : this.heightAxis);
        const ry = this._worldToReal(vals[1],
          fi === 1 ? this.flowAxis : wi === 1 ? this.widthAxis : this.heightAxis);
        const rz = this._worldToReal(vals[2],
          fi === 2 ? this.flowAxis : wi === 2 ? this.widthAxis : this.heightAxis);

        // Sample velocity from FEniCSx grid (returns m/s)
        const vel_real = this._sampleVelocityField(rx, ry, rz);
        speed = vel_real * this.worldScale;
      } else {
        // Analytical Poiseuille fallback
        const nw = Math.max(0, Math.min(1,
          (widthPos - this.widthAxis.min) / this.widthAxis.size));
        const nh = Math.max(0, Math.min(1,
          (heightPos - this.heightAxis.min) / this.heightAxis.size));
        speed = this.u_max_world * 4 * nw * (1 - nw) * nh * (1 - nh);
      }

      // Advance along flow axis
      flowPos += speed * dt * this.speedMultiplier;

      // Respawn at inlet if past outlet
      if (flowPos > this.flowAxis.max) {
        flowPos = this.flowAxis.min + Math.random() * 0.1 * this.flowAxis.size;
        widthPos = this.widthAxis.min + Math.random() * this.widthAxis.size;
        heightPos = this.heightAxis.min + Math.random() * this.heightAxis.size;
      }

      this.positions[i3 + fi] = flowPos;
      this.positions[i3 + wi] = widthPos;
      this.positions[i3 + hi] = heightPos;

      this.speeds[i] = Math.min(1, speed / Math.max(this.u_max_world, 0.001));
    }

    this.particles.geometry.attributes.position.needsUpdate = true;
    this.particles.geometry.attributes.a_speed.needsUpdate = true;
  }

  setFlowRate(flowRate_m3s) {
    this.flowRate = flowRate_m3s;
    this._updateVelocity();
  }

  setChannelHeight(height_m) {
    this.H_real = height_m;
    this._updateVelocity();
  }

  setCount(count) {
    if (count === this.count) return;
    this.count = count;
    this.scene.remove(this.particles);
    this._init();
  }

  setVisible(visible) {
    this.visible = visible;
    if (this.particles) this.particles.visible = visible;
  }

  setSpeedMultiplier(mult) {
    this.speedMultiplier = mult;
  }
}

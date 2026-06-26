/**
 * reactor.js — Three.js glTF reactor model loader
 * Loads 3 pre-exported meshes (full, Y-clip, Z-clip) and manages view switching.
 */

import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export class ReactorModel {
  constructor(scene) {
    this.scene = scene;
    this.models = {};       // 'full' | 'yclip' | 'zclip'
    this.activeView = 'full';
    this.wireframeEnabled = false;
    this.loader = new GLTFLoader();
  }

  /**
   * Load all 3 glTF models from /data/ directory.
   * Returns a promise that resolves when all are loaded.
   */
  async loadAll() {
    const files = {
      full: '/data/reactor_full.gltf',
      yclip: '/data/reactor_yclip.gltf',
      zclip: '/data/reactor_zclip.gltf',
    };

    const promises = Object.entries(files).map(([key, url]) => {
      return new Promise((resolve, reject) => {
        this.loader.load(
          url,
          (gltf) => {
            const model = gltf.scene;
            model.visible = (key === this.activeView);

            // Center and scale the model
            const box = new THREE.Box3().setFromObject(model);
            const center = box.getCenter(new THREE.Vector3());
            const size = box.getSize(new THREE.Vector3());
            const maxDim = Math.max(size.x, size.y, size.z);
            const scale = 4 / maxDim;

            model.position.sub(center).multiplyScalar(scale);
            model.scale.setScalar(scale);

            // Enhance materials
            model.traverse((child) => {
              if (child.isMesh) {
                child.material.side = THREE.DoubleSide;
                if (child.material.transparent === undefined) {
                  child.material.transparent = true;
                }
                child.material.opacity = 0.92;
                child.castShadow = true;
                child.receiveShadow = true;
              }
            });

            this.models[key] = model;
            this.scene.add(model);
            resolve(model);
          },
          undefined,
          reject
        );
      });
    });

    await Promise.all(promises);
    return this.models;
  }

  /**
   * Switch active view: 'full', 'yclip', or 'zclip'.
   */
  setView(viewName) {
    if (!this.models[viewName]) return;
    this.activeView = viewName;
    Object.entries(this.models).forEach(([key, model]) => {
      model.visible = (key === viewName);
    });
  }

  /**
   * Toggle wireframe on/off for all models.
   */
  setWireframe(enabled) {
    this.wireframeEnabled = enabled;
    Object.values(this.models).forEach((model) => {
      model.traverse((child) => {
        if (child.isMesh) {
          child.material.wireframe = enabled;
        }
      });
    });
  }

  /**
   * Set opacity for all models (0 = invisible, 1 = solid).
   */
  setOpacity(opacity) {
    Object.values(this.models).forEach((model) => {
      model.traverse((child) => {
        if (child.isMesh) {
          child.material.transparent = true;
          child.material.opacity = opacity;
          child.material.needsUpdate = true;
        }
      });
    });
  }

  /**
   * Get bounding box (post-transform) for particle alignment.
   * @param {string} [viewName] - 'full', 'yclip', or 'zclip'
   */
  getWorldBounds(viewName) {
    const key = viewName || 'full';
    const model = this.models[key];
    if (!model) return null;
    return new THREE.Box3().setFromObject(model);
  }

  /**
   * Get bounding info for camera positioning.
   */
  getBounds() {
    const model = this.models[this.activeView];
    if (!model) return null;
    const box = new THREE.Box3().setFromObject(model);
    return {
      center: box.getCenter(new THREE.Vector3()),
      size: box.getSize(new THREE.Vector3()),
    };
  }
}

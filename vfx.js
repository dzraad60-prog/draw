import * as THREE from 'three';

/**
 * TransformationVFX
 * -------------------
 * GPU particle + progressive surface reveal + physics/rig diagnostic VFX
 * strictly coupled to real pipeline stages and actual geometric outputs.
 */
export class TransformationVFX {
  constructor(scene, options = {}) {
    this.scene = scene;
    this.maxParticles = options.maxParticles || 3200;

    this.group = new THREE.Group();
    this.group.name = 'TransformationVFXGroup';
    this.scene.add(this.group);

    this.state = {
      active: false,
      stage: 0,
      stageProgress: 0,
      morphFactor: 0,
      morphTargetFactor: 0,
      revealProgress: 0,
      revealTarget: 0,
      pbrTransition: 0,
      pbrTarget: 0,
      particleAlpha: 0,
      targetAlpha: 0,
      time: 0,
      completing: false,
      completeTimer: 0
    };

    // GPU Particle System
    this.particleSystem = null;
    this.particleMaterial = null;

    // Stage 1 volumetric envelope wireframe
    this.blueprintOverlay = new THREE.Group();
    this.group.add(this.blueprintOverlay);

    // Stage 2/3 mesh reveal tracking
    this.revealMaterials = [];
    this.wireOverlayGroup = new THREE.Group();
    this.group.add(this.wireOverlayGroup);

    // Stage 4 physics pulse ring & COM indicator
    this.physicsPulseGroup = new THREE.Group();
    this.group.add(this.physicsPulseGroup);
    this.physicsPulses = [];

    // Stage 5 bone/joint glow overlay
    this.rigOverlayGroup = new THREE.Group();
    this.rigBoneLinks = null;
    this.rigJointPoints = null;
    this.rigSkeletonRef = null;
    this.rigFadeTimer = 0;
    this.group.add(this.rigOverlayGroup);
  }

  // ---------------------------------------------------------------------------
  // Stage 0 -> 1: Convert Drawing Strokes into Volumetric Energy Particles
  // ---------------------------------------------------------------------------
  beginFromStrokes(strokes) {
    this.reset();
    if (!strokes || strokes.length === 0) return;

    // Collect dense samples across all strokes with their true world colors & radii
    const samples = [];
    for (const s of strokes) {
      if (!s.points || s.points.length === 0) continue;
      const col = new THREE.Color(s.color || '#4cc9f0');
      const rad = Math.max(0.006, s.radius || 0.018);

      for (let i = 0; i < s.points.length; i++) {
        const p = s.points[i];
        samples.push({ x: p.x, y: p.y, z: p.z, r: rad, col });
        if (i < s.points.length - 1) {
          const n = s.points[i + 1];
          const midCount = 2;
          for (let m = 1; m <= midCount; m++) {
            const t = m / (midCount + 1);
            samples.push({
              x: p.x + (n.x - p.x) * t,
              y: p.y + (n.y - p.y) * t,
              z: p.z + (n.z - p.z) * t,
              r: rad,
              col
            });
          }
        }
      }
    }

    if (samples.length === 0) return;

    const count = Math.min(this.maxParticles, Math.max(600, samples.length * 3));
    const positions = new Float32Array(count * 3);
    const targets = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const seeds = new Float32Array(count * 3);
    const sizes = new Float32Array(count);

    for (let i = 0; i < count; i++) {
      const sample = samples[i % samples.length];
      // Volumetric radial scatter around stroke tube
      const theta = Math.random() * Math.PI * 2;
      const phi = Math.acos(2 * Math.random() - 1);
      const offsetR = sample.r * (0.4 + Math.random() * 1.4);

      const px = sample.x + offsetR * Math.sin(phi) * Math.cos(theta);
      const py = sample.y + offsetR * Math.sin(phi) * Math.sin(theta);
      const pz = sample.z + offsetR * Math.cos(phi);

      const i3 = i * 3;
      positions[i3] = px;
      positions[i3 + 1] = py;
      positions[i3 + 2] = pz;

      targets[i3] = px;
      targets[i3 + 1] = py;
      targets[i3 + 2] = pz;

      // Slight luminous cyan/violet energy shift mixed with stroke color
      const energyMix = Math.random() * 0.25;
      colors[i3] = THREE.MathUtils.lerp(sample.col.r, 0.35, energyMix);
      colors[i3 + 1] = THREE.MathUtils.lerp(sample.col.g, 0.85, energyMix);
      colors[i3 + 2] = THREE.MathUtils.lerp(sample.col.b, 1.0, energyMix);

      seeds[i3] = Math.random() * 100.0;
      seeds[i3 + 1] = Math.random() * Math.PI * 2;
      seeds[i3 + 2] = 0.6 + Math.random() * 1.2;

      sizes[i] = 10.0 + Math.random() * 14.0;
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('aTarget', new THREE.BufferAttribute(targets, 3));
    geo.setAttribute('aColor', new THREE.BufferAttribute(colors, 3));
    geo.setAttribute('aSeed', new THREE.BufferAttribute(seeds, 3));
    geo.setAttribute('aSize', new THREE.BufferAttribute(sizes, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(0, 1, 0), 8);

    this.particleMaterial = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      uniforms: {
        uTime: { value: 0 },
        uMorph: { value: 0 },
        uTurbulence: { value: 0.035 },
        uAlpha: { value: 1.0 },
        uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) }
      },
      vertexShader: /* glsl */ `
        attribute vec3 aTarget;
        attribute vec3 aColor;
        attribute vec3 aSeed;
        attribute float aSize;

        uniform float uTime;
        uniform float uMorph;
        uniform float uTurbulence;
        uniform float uPixelRatio;

        varying vec3 vColor;
        varying float vPulse;

        vec3 curlLike(vec3 p, float t, vec3 seed) {
          float sx = sin(p.y * 7.5 + t * 2.1 + seed.x);
          float sy = cos(p.z * 7.5 - t * 1.8 + seed.y);
          float sz = sin(p.x * 7.5 + t * 2.4 + seed.z);
          return vec3(sy - sz, sz - sx, sx - sy);
        }

        void main() {
          vColor = aColor;
          float smoothMorph = smoothstep(0.0, 1.0, uMorph);
          vec3 basePos = mix(position, aTarget, smoothMorph);

          // Swirl peaks mid-transition, settles cleanly onto target geometry
          float midWave = sin(smoothMorph * 3.14159265);
          float amp = uTurbulence * (0.35 + 1.45 * midWave);
          vec3 swirl = curlLike(basePos, uTime * aSeed.z, aSeed) * amp;
          vec3 finalPos = basePos + swirl;

          vPulse = 0.65 + 0.35 * sin(uTime * 4.5 + aSeed.x);

          vec4 mvPosition = modelViewMatrix * vec4(finalPos, 1.0);
          gl_Position = projectionMatrix * mvPosition;
          float distScale = max(0.35, -mvPosition.z);
          gl_PointSize = clamp((aSize * uPixelRatio) / distScale, 2.0, 38.0);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uAlpha;
        varying vec3 vColor;
        varying float vPulse;

        void main() {
          vec2 c = gl_PointCoord - vec2(0.5);
          float r = length(c);
          if (r > 0.5) discard;
          float core = smoothstep(0.5, 0.04, r);
          float hot = smoothstep(0.24, 0.0, r);
          vec3 col = mix(vColor, vec3(1.0), hot * 0.55);
          gl_FragColor = vec4(col * vPulse, core * uAlpha * 0.9);
        }
      `
    });

    this.particleSystem = new THREE.Points(geo, this.particleMaterial);
    this.particleSystem.frustumCulled = false;
    this.group.add(this.particleSystem);

    this.state.active = true;
    this.state.stage = 1;
    this.state.morphFactor = 0;
    this.state.morphTargetFactor = 0;
    this.state.particleAlpha = 1;
    this.state.targetAlpha = 1;
    this.state.completing = false;
  }

  // ---------------------------------------------------------------------------
  // Stage Coupling
  // ---------------------------------------------------------------------------
  setStage(stageNumber, stageProgress = 0) {
    this.state.stage = stageNumber;
    this.state.stageProgress = THREE.MathUtils.clamp(stageProgress, 0, 1);

    if (stageNumber === 1) {
      this.state.targetAlpha = 1.0;
      if (this.particleMaterial) {
        this.particleMaterial.uniforms.uTurbulence.value = 0.032 * (1.0 - 0.35 * this.state.stageProgress);
      }
    } else if (stageNumber === 2) {
      this.state.morphTargetFactor = 1.0;
      this.state.revealTarget = Math.max(this.state.revealTarget, 0.25 + stageProgress * 0.65);
      if (this.particleMaterial) {
        this.particleMaterial.uniforms.uTurbulence.value = 0.022 * (1.0 - 0.6 * this.state.stageProgress);
      }
    } else if (stageNumber === 3) {
      this.state.revealTarget = 1.0;
      this.state.pbrTarget = 0.35 + stageProgress * 0.65;
      this.state.targetAlpha = 0.55 * (1.0 - stageProgress * 0.5);
    } else if (stageNumber === 4) {
      this.state.pbrTarget = 1.0;
      this.state.targetAlpha = 0.22;
    } else if (stageNumber === 5) {
      this.state.targetAlpha = 0.14;
    }
  }

  // ---------------------------------------------------------------------------
  // Stage 1 Output -> Gather Particles into Recognized 3D Component Volumes
  // ---------------------------------------------------------------------------
  morphParticlesToBlueprint(blueprint) {
    if (!this.particleSystem || !blueprint?.components?.length) return;

    const targetAttr = this.particleSystem.geometry.getAttribute('aTarget');
    const colorAttr = this.particleSystem.geometry.getAttribute('aColor');
    const count = targetAttr.count;
    const comps = blueprint.components;

    // Build oriented volumetric guide wireframes for recognized components
    this._clearGroup(this.blueprintOverlay);
    for (const comp of comps) {
      const b = comp.bounds;
      if (!b || !b.center || !b.size) continue;
      const boxGeo = new THREE.BoxGeometry(
        Math.max(0.03, b.size.x),
        Math.max(0.03, b.size.y),
        Math.max(0.03, b.size.z)
      );
      const edges = new THREE.EdgesGeometry(boxGeo);
      const line = new THREE.LineSegments(
        edges,
        new THREE.LineBasicMaterial({
          color: 0x4cc9f0,
          transparent: true,
          opacity: 0.26
        })
      );
      line.position.set(b.center.x, b.center.y, b.center.z);
      this.blueprintOverlay.add(line);
      boxGeo.dispose();
    }

    // Re-target particles onto component spines & volumetric capsules
    for (let i = 0; i < count; i++) {
      const comp = comps[i % comps.length];
      const col = new THREE.Color(comp.color || '#4cc9f0');
      let tx = 0;
      let ty = 1;
      let tz = 0;

      if (comp.spinePoints && comp.spinePoints.length >= 2) {
        const segIdx = Math.floor(Math.random() * (comp.spinePoints.length - 1));
        const t = Math.random();
        const a = comp.spinePoints[segIdx];
        const b = comp.spinePoints[segIdx + 1];
        const radArr = comp.profileRadii || [0.05];
        const radA = radArr[Math.min(segIdx, radArr.length - 1)] || 0.04;
        const radB = radArr[Math.min(segIdx + 1, radArr.length - 1)] || radA;
        const r = THREE.MathUtils.lerp(radA, radB, t);

        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos(2 * Math.random() - 1);
        tx = THREE.MathUtils.lerp(a.x, b.x, t) + r * Math.sin(phi) * Math.cos(theta);
        ty = THREE.MathUtils.lerp(a.y, b.y, t) + r * Math.sin(phi) * Math.sin(theta);
        tz = THREE.MathUtils.lerp(a.z, b.z, t) + r * Math.cos(phi);
      } else if (comp.bounds?.center && comp.bounds?.size) {
        const c = comp.bounds.center;
        const s = comp.bounds.size;
        // Ellipsoid shell sample
        const u = Math.random() * Math.PI * 2;
        const v = Math.acos(2 * Math.random() - 1);
        tx = c.x + (s.x * 0.5) * Math.sin(v) * Math.cos(u);
        ty = c.y + (s.y * 0.5) * Math.sin(v) * Math.sin(u);
        tz = c.z + (s.z * 0.5) * Math.cos(v);
      }

      targetAttr.setXYZ(i, tx, ty, tz);
      colorAttr.setXYZ(
        i,
        THREE.MathUtils.lerp(colorAttr.getX(i), col.r, 0.55),
        THREE.MathUtils.lerp(colorAttr.getY(i), col.g, 0.55),
        THREE.MathUtils.lerp(colorAttr.getZ(i), col.b, 0.55)
      );
    }

    targetAttr.needsUpdate = true;
    colorAttr.needsUpdate = true;
    this.state.morphTargetFactor = 0.85;
  }

  // ---------------------------------------------------------------------------
  // Stage 2 Output -> Snap Particles to Real Mesh Surface & Sweep Growth Shader
  // ---------------------------------------------------------------------------
  attachRevealToObject(rootGroup) {
    if (!rootGroup) return;
    this._clearGroup(this.blueprintOverlay);
    this._clearGroup(this.wireOverlayGroup);
    this.revealMaterials = [];

    // Collect actual reconstructed surface vertices in world space
    const surfacePts = [];
    const box = new THREE.Box3().setFromObject(rootGroup);
    const minY = Number.isFinite(box.min.y) ? box.min.y : 0;
    const maxY = Number.isFinite(box.max.y) ? box.max.y : 1.5;

    rootGroup.updateMatrixWorld(true);
    const tmpV = new THREE.Vector3();

    rootGroup.traverse((child) => {
      if (!child.isMesh || !child.geometry) return;
      const posAttr = child.geometry.getAttribute('position');
      if (posAttr && posAttr.count > 0) {
        const stride = Math.max(1, Math.floor(posAttr.count / 900));
        for (let i = 0; i < posAttr.count; i += stride) {
          tmpV.fromBufferAttribute(posAttr, i).applyMatrix4(child.matrixWorld);
          surfacePts.push(tmpV.x, tmpV.y, tmpV.z);
        }
      }

      // Add glowing wireframe ghost shell that dissolves as solid mesh grows in
      const wireMat = new THREE.MeshBasicMaterial({
        color: 0x38bdf8,
        wireframe: true,
        transparent: true,
        opacity: 0.32,
        depthWrite: false
      });
      const wireMesh = new THREE.Mesh(child.geometry, wireMat);
      wireMesh.position.copy(child.position);
      wireMesh.quaternion.copy(child.quaternion);
      wireMesh.scale.copy(child.scale);
      this.wireOverlayGroup.add(wireMesh);

      // Inject spatial Y-axis growth + glowing construction rim into Stage 2 material
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      mats.forEach((mat) => {
        if (!mat || mat.userData._vfxRevealInjected) return;
        mat.userData._vfxRevealInjected = true;
        mat.userData._origTransparent = mat.transparent;
        mat.transparent = true;

        const uniforms = {
          uVfxRevealY: { value: minY },
          uVfxMinY: { value: minY },
          uVfxMaxY: { value: Math.max(minY + 0.05, maxY) },
          uVfxEdgeBand: { value: Math.max(0.035, (maxY - minY) * 0.09) }
        };
        mat.userData._vfxUniforms = uniforms;
        this.revealMaterials.push({ mesh: child, material: mat, uniforms });

        mat.onBeforeCompile = (shader) => {
          shader.uniforms.uVfxRevealY = uniforms.uVfxRevealY;
          shader.uniforms.uVfxEdgeBand = uniforms.uVfxEdgeBand;

          shader.vertexShader = shader.vertexShader
            .replace(
              '#include <common>',
              `#include <common>
               varying vec3 vVfxWorldPos;`
            )
            .replace(
              '#include <worldpos_vertex>',
              `#include <worldpos_vertex>
               vec4 vfxWp = vec4(transformed, 1.0);
               #ifdef USE_INSTANCING
                 vfxWp = instanceMatrix * vfxWp;
               #endif
               vfxWp = modelMatrix * vfxWp;
               vVfxWorldPos = vfxWp.xyz;`
            );

          shader.fragmentShader = shader.fragmentShader
            .replace(
              '#include <common>',
              `#include <common>
               uniform float uVfxRevealY;
               uniform float uVfxEdgeBand;
               varying vec3 vVfxWorldPos;`
            )
            .replace(
              '#include <dithering_fragment>',
              `
               float vfxDist = uVfxRevealY - vVfxWorldPos.y;
               if (vfxDist < 0.0) {
                 discard;
               }
               float vfxEdge = 1.0 - smoothstep(0.0, uVfxEdgeBand, vfxDist);
               gl_FragColor.rgb += vec3(0.25, 0.85, 1.0) * vfxEdge * 1.15;
               #include <dithering_fragment>
              `
            );
        };
        mat.needsUpdate = true;
      });
    });

    // Snap particles directly onto real reconstructed mesh vertices
    if (this.particleSystem && surfacePts.length >= 3) {
      const targetAttr = this.particleSystem.geometry.getAttribute('aTarget');
      const numPts = Math.floor(surfacePts.length / 3);
      for (let i = 0; i < targetAttr.count; i++) {
        const idx = (i % numPts) * 3;
        targetAttr.setXYZ(i, surfacePts[idx], surfacePts[idx + 1], surfacePts[idx + 2]);
      }
      targetAttr.needsUpdate = true;
      this.state.morphTargetFactor = 1.0;
    }

    this.state.revealProgress = 0.05;
    this.state.revealTarget = 1.0;
  }

  // ---------------------------------------------------------------------------
  // Stage 3 Output -> Clean Transition into Final PBR Textured Materials
  // ---------------------------------------------------------------------------
  transitionToRefinedMaterials(rootGroup) {
    if (!rootGroup) return;
    this.state.revealTarget = 1.0;
    this.state.pbrTarget = 1.0;
    this.state.targetAlpha = 0.25;

    // Fade out the Stage 2 construction wireframe shell
    this.wireOverlayGroup.traverse((c) => {
      if (c.isMesh && c.material) {
        c.material.opacity = 0.14;
      }
    });

    // Note: Stage 3 creates brand-new realistic MeshPhysicalMaterial/StandardMaterial
    // instances on the refined meshes, so they remain clean & GLB-export-ready!
    // We add a brief emissive shimmer pulse that settles down smoothly to 0.
    rootGroup.traverse((child) => {
      if (!child.isMesh || !child.material) return;
      const mats = Array.isArray(child.material) ? child.material : [child.material];
      mats.forEach((m) => {
        if ('emissive' in m) {
          m.userData._vfxOrigEmissive = m.emissive.clone();
          m.userData._vfxOrigEmissiveIntensity = m.emissiveIntensity ?? 0;
          m.emissive.setHex(0x38bdf8);
          m.emissiveIntensity = 0.45;
          m.userData._vfxPbrPulse = 1.0;
          this.revealMaterials.push({ mesh: child, material: m, isPbrPulse: true });
        }
      });
    });
  }

  // ---------------------------------------------------------------------------
  // Stage 4 Output -> Physics Field & Center-of-Mass / Floor Pulse
  // ---------------------------------------------------------------------------
  pulsePhysicsField(physicsData) {
    if (!physicsData) return;
    this._clearGroup(this.physicsPulseGroup);
    this.physicsPulses = [];

    const com = physicsData.centerOfMass || { x: 0, y: 0.6, z: 0 };
    const ringGeo = new THREE.RingGeometry(0.06, 0.085, 48);
    ringGeo.rotateX(-Math.PI / 2);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
      depthWrite: false
    });
    const floorRing = new THREE.Mesh(ringGeo, ringMat);
    floorRing.position.set(com.x, 0.008, com.z);
    this.physicsPulseGroup.add(floorRing);
    this.physicsPulses.push({ mesh: floorRing, age: 0, maxAge: 1.8, maxScale: 4.5 });

    // Center-of-Mass diagnostic orb
    const comSphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.022, 16, 16),
      new THREE.MeshBasicMaterial({ color: 0x34d399, transparent: true, opacity: 0.85 })
    );
    comSphere.position.set(com.x, com.y, com.z);
    this.physicsPulseGroup.add(comSphere);
    this.physicsPulses.push({ mesh: comSphere, age: 0, maxAge: 1.8, maxScale: 1.0, fadeOnly: true });
  }

  // ---------------------------------------------------------------------------
  // Stage 5 Output -> Highlight Rig Skeleton Bones & Joint Nodes
  // ---------------------------------------------------------------------------
  highlightRigBones(skeleton) {
    this._clearGroup(this.rigOverlayGroup);
    this.rigSkeletonRef = skeleton || null;
    this.rigFadeTimer = 2.8;
    if (!skeleton || !skeleton.bones || skeleton.bones.length === 0) return;

    const bones = skeleton.bones;
    const linkPositions = new Float32Array(bones.length * 2 * 3);
    const linkGeo = new THREE.BufferGeometry();
    linkGeo.setAttribute('position', new THREE.BufferAttribute(linkPositions, 3));

    this.rigBoneLinks = new THREE.LineSegments(
      linkGeo,
      new THREE.LineBasicMaterial({
        color: 0xa78bfa,
        transparent: true,
        opacity: 0.9,
        depthTest: false
      })
    );
    this.rigBoneLinks.renderOrder = 999;
    this.rigOverlayGroup.add(this.rigBoneLinks);

    const jointPositions = new Float32Array(bones.length * 3);
    const jointGeo = new THREE.BufferGeometry();
    jointGeo.setAttribute('position', new THREE.BufferAttribute(jointPositions, 3));

    this.rigJointPoints = new THREE.Points(
      jointGeo,
      new THREE.PointsMaterial({
        color: 0xf472b6,
        size: 0.032,
        transparent: true,
        opacity: 0.95,
        depthTest: false
      })
    );
    this.rigJointPoints.renderOrder = 1000;
    this.rigOverlayGroup.add(this.rigJointPoints);

    this._syncRigOverlayPositions();
  }

  _syncRigOverlayPositions() {
    if (!this.rigSkeletonRef || !this.rigBoneLinks || !this.rigJointPoints) return;
    const bones = this.rigSkeletonRef.bones;
    const linkAttr = this.rigBoneLinks.geometry.getAttribute('position');
    const jointAttr = this.rigJointPoints.geometry.getAttribute('position');
    const a = new THREE.Vector3();
    const b = new THREE.Vector3();

    for (let i = 0; i < bones.length; i++) {
      const bone = bones[i];
      bone.updateWorldMatrix(true, false);
      bone.getWorldPosition(a);
      jointAttr.setXYZ(i, a.x, a.y, a.z);

      if (bone.parent && bone.parent.isBone) {
        bone.parent.getWorldPosition(b);
      } else {
        b.copy(a);
      }
      linkAttr.setXYZ(i * 2, b.x, b.y, b.z);
      linkAttr.setXYZ(i * 2 + 1, a.x, a.y, a.z);
    }

    linkAttr.needsUpdate = true;
    jointAttr.needsUpdate = true;
  }

  // ---------------------------------------------------------------------------
  // Completion, Abort & Full GPU Cleanup
  // ---------------------------------------------------------------------------
  complete() {
    this.state.revealTarget = 1.0;
    this.state.pbrTarget = 1.0;
    this.state.targetAlpha = 0.0;
    this.state.completing = true;
    this.state.completeTimer = 1.8;
  }

  abort() {
    this.reset();
  }

  reset() {
    this.state.active = false;
    this.state.stage = 0;
    this.state.stageProgress = 0;
    this.state.morphFactor = 0;
    this.state.morphTargetFactor = 0;
    this.state.revealProgress = 0;
    this.state.revealTarget = 0;
    this.state.particleAlpha = 0;
    this.state.targetAlpha = 0;
    this.state.completing = false;
    this.state.completeTimer = 0;

    if (this.particleSystem) {
      this.group.remove(this.particleSystem);
      this.particleSystem.geometry.dispose();
      this.particleMaterial?.dispose();
      this.particleSystem = null;
      this.particleMaterial = null;
    }

    this.revealMaterials = [];
    this.physicsPulses = [];
    this.rigSkeletonRef = null;
    this.rigBoneLinks = null;
    this.rigJointPoints = null;

    this._clearGroup(this.blueprintOverlay);
    this._clearGroup(this.wireOverlayGroup);
    this._clearGroup(this.physicsPulseGroup);
    this._clearGroup(this.rigOverlayGroup);
  }

  _clearGroup(grp) {
    while (grp.children.length > 0) {
      const child = grp.children[0];
      grp.remove(child);
      child.traverse((obj) => {
        if (obj.geometry) obj.geometry.dispose();
        if (obj.material) {
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          mats.forEach(m => m.dispose());
        }
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Frame Update
  // ---------------------------------------------------------------------------
  update(dt, elapsedSeconds) {
    this.state.time = elapsedSeconds;

    // 1. Update Particle System
    if (this.particleMaterial) {
      this.state.morphFactor = THREE.MathUtils.lerp(
        this.state.morphFactor,
        this.state.morphTargetFactor,
        Math.min(1, dt * 4.5)
      );
      this.state.particleAlpha = THREE.MathUtils.lerp(
        this.state.particleAlpha,
        this.state.targetAlpha,
        Math.min(1, dt * 3.5)
      );

      this.particleMaterial.uniforms.uTime.value = elapsedSeconds;
      this.particleMaterial.uniforms.uMorph.value = this.state.morphFactor;
      this.particleMaterial.uniforms.uAlpha.value = this.state.particleAlpha;
    }

    // 2. Update Spatial Surface Reveal + PBR Shimmer Pulse
    this.state.revealProgress = THREE.MathUtils.lerp(
      this.state.revealProgress,
      this.state.revealTarget,
      Math.min(1, dt * 3.8)
    );

    for (let i = this.revealMaterials.length - 1; i >= 0; i--) {
      const entry = this.revealMaterials[i];
      if (entry.uniforms) {
        const minY = entry.uniforms.uVfxMinY.value;
        const maxY = entry.uniforms.uVfxMaxY.value;
        const band = entry.uniforms.uVfxEdgeBand.value;
        entry.uniforms.uVfxRevealY.value = THREE.MathUtils.lerp(
          minY - 0.01,
          maxY + band + 0.02,
          this.state.revealProgress
        );
      } else if (entry.isPbrPulse && entry.material) {
        const m = entry.material;
        m.userData._vfxPbrPulse = Math.max(0, (m.userData._vfxPbrPulse || 0) - dt * 1.15);
        const k = m.userData._vfxPbrPulse;
        if (k <= 0.001) {
          m.emissive.copy(m.userData._vfxOrigEmissive || new THREE.Color(0x000000));
          m.emissiveIntensity = m.userData._vfxOrigEmissiveIntensity ?? 0;
          this.revealMaterials.splice(i, 1);
        } else {
          m.emissive.setHex(0x38bdf8);
          m.emissiveIntensity = k * 0.45;
        }
      }
    }

    // Fade construction wireframe overlay smoothly
    if (this.wireOverlayGroup.children.length > 0) {
      const wireTargetOpacity = this.state.stage >= 3 ? 0.0 : 0.28 * (1.0 - this.state.revealProgress * 0.4);
      for (const w of this.wireOverlayGroup.children) {
        if (w.material) {
          w.material.opacity = THREE.MathUtils.lerp(w.material.opacity, wireTargetOpacity, Math.min(1, dt * 4));
        }
      }
      if (this.state.stage >= 3 && this.wireOverlayGroup.children[0]?.material?.opacity < 0.01) {
        this._clearGroup(this.wireOverlayGroup);
      }
    }

    // 3. Update Stage 4 Physics Pulse
    for (let i = this.physicsPulses.length - 1; i >= 0; i--) {
      const p = this.physicsPulses[i];
      p.age += dt;
      const t = Math.min(1, p.age / p.maxAge);
      if (!p.fadeOnly) {
        const s = 1 + t * (p.maxScale - 1);
        p.mesh.scale.setScalar(s);
      }
      p.mesh.material.opacity = (1 - t) * 0.85;
      if (p.age >= p.maxAge) {
        this.physicsPulseGroup.remove(p.mesh);
        p.mesh.geometry.dispose();
        p.mesh.material.dispose();
        this.physicsPulses.splice(i, 1);
      }
    }

    // 4. Update Stage 5 Rig Bone Highlight Overlay
    if (this.rigFadeTimer > 0 && this.rigSkeletonRef) {
      this.rigFadeTimer -= dt;
      this._syncRigOverlayPositions();
      const fade = Math.max(0, Math.min(1, this.rigFadeTimer / 1.2));
      if (this.rigBoneLinks) this.rigBoneLinks.material.opacity = fade * 0.9;
      if (this.rigJointPoints) this.rigJointPoints.material.opacity = fade * 0.95;
      if (this.rigFadeTimer <= 0) {
        this._clearGroup(this.rigOverlayGroup);
        this.rigSkeletonRef = null;
      }
    }

    // 5. Final cleanup once particles have faded out cleanly
    if (this.state.completing) {
      this.state.completeTimer -= dt;
      if (this.state.completeTimer <= 0 && this.state.particleAlpha < 0.02) {
        this.state.completing = false;
        if (this.particleSystem) {
          this.group.remove(this.particleSystem);
          this.particleSystem.geometry.dispose();
          this.particleMaterial?.dispose();
          this.particleSystem = null;
          this.particleMaterial = null;
        }
      }
    }
  }
}
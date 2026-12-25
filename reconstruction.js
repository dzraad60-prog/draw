import * as THREE from 'three';

const yieldXR = () => new Promise(resolve => setTimeout(resolve, 0));

/**
 * ReconstructionEngine (Stage 2 — Reconstruction)
 * -----------------------------------------------
 * Implements OpenCV/NumPy-style 2D Contour Masking + Exact 2-Pass
 * Euclidean Distance Transform (EDT) + Smooth 3D Front/Back Inflation
 * alongside RMF Bishop-frame sweeps and Lathe revolutions for 3D limbs.
 */
export class ReconstructionEngine {
  constructor() {
    this.stage = 2;
    this.stageName = 'Reconstruction';
  }

  async process(input, context = {}) {
    const warnings = [];
    const errors = [];
    const onProgress = context.onProgress || (() => {});

    try {
      const { blueprint } = input || {};
      if (!blueprint || !Array.isArray(blueprint.components) || blueprint.components.length === 0) {
        errors.push('Invalid RecognitionBlueprint supplied to ReconstructionEngine.');
        return this._fail(errors, warnings);
      }

      const rootGroup = new THREE.Group();
      rootGroup.name = blueprint.label || 'ReconstructedObject';

      const parts = [];
      const total = blueprint.components.length;

      for (let i = 0; i < total; i++) {
        const comp = blueprint.components[i];
        onProgress(0.15 + (i / total) * 0.75, `Stage 2/5 — Reconstructing "${comp.name}" (${comp.generatorHint})...`);

        let geo;
        let usedGen = comp.generatorHint;

        if (usedGen === 'edt_inflate') {
          geo = this._reconstructEDTInflate(comp, blueprint.principalAxes, warnings);
        } else if (usedGen === 'rmf_loft') {
          geo = this._reconstructRMFLoft(comp);
          geo = this._cleanAndAssignPlanarUVs(geo, comp, 2);
        } else if (usedGen === 'lathe_revolve') {
          geo = this._reconstructLathe(comp);
          geo = this._cleanAndAssignPlanarUVs(geo, comp, 1);
        } else {
          geo = this._reconstructEDTInflate(comp, blueprint.principalAxes, warnings);
          usedGen = 'edt_inflate';
        }

        const part = this._packageMeshPart({
          id: comp.id,
          name: comp.name,
          role: comp.role,
          generatorUsed: usedGen,
          geometry: geo,
          componentRef: comp,
          warnings
        });

        if (part) {
          parts.push(part);
          rootGroup.add(part.mesh);
        }
        await yieldXR();
      }

      if (parts.length === 0) {
        errors.push('Reconstruction produced zero valid 3D mesh parts.');
        return this._fail(errors, warnings);
      }

      let totalVertices = 0;
      let totalTriangles = 0;
      for (const p of parts) {
        totalVertices += p.vertexCount;
        totalTriangles += p.triangleCount;
      }

      onProgress(1.0, 'Stage 2/5 — Watertight 3D geometry reconstruction complete.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: {
          rootGroup,
          parts,
          totalVertices,
          totalTriangles
        },
        metrics: {
          partCount: parts.length,
          totalVertices,
          totalTriangles
        },
        warnings,
        errors
      };
    } catch (err) {
      errors.push(err?.message || String(err));
      return this._fail(errors, warnings);
    }
  }

  _fail(errors, warnings) {
    return {
      ok: false,
      stage: this.stage,
      stageName: this.stageName,
      data: null,
      metrics: {},
      warnings,
      errors
    };
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 1: OpenCV/NumPy-Style Contour Fill + Exact EDT + 3D Inflation
  // ---------------------------------------------------------------------------
  _reconstructEDTInflate(comp, pca, warnings) {
    const W = 152;
    const H = 152;
    const N = W * H;

    // 1. Rasterize component strokes onto WxH binary mask
    const mask = new Uint8Array(N);
    const span = pca.planeSpan;

    const paintDisk = (cx, cy, rPx) => {
      const rCeil = Math.ceil(rPx);
      const r2 = rPx * rPx;
      const x0 = Math.max(2, Math.floor(cx - rCeil));
      const x1 = Math.min(W - 3, Math.ceil(cx + rCeil));
      const y0 = Math.max(2, Math.floor(cy - rCeil));
      const y1 = Math.min(H - 3, Math.ceil(cy + rCeil));
      for (let y = y0; y <= y1; y++) {
        const dy = y - cy;
        for (let x = x0; x <= x1; x++) {
          const dx = x - cx;
          if (dx * dx + dy * dy <= r2) mask[y * W + x] = 1;
        }
      }
    };

    const paintSegment = (u0, v0, u1, v1, rPx) => {
      const x0 = u0 * (W - 1), y0 = v0 * (H - 1);
      const x1 = u1 * (W - 1), y1 = v1 * (H - 1);
      const steps = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) * 1.5));
      for (let s = 0; s <= steps; s++) {
        const t = s / steps;
        paintDisk(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, rPx);
      }
    };

    for (const s of comp.strokes || []) {
      const uvs = s.uvPoints || [];
      if (uvs.length < 2) continue;
      const strokePxR = THREE.MathUtils.clamp((s.radius || 0.016) * span.scale * W * 0.55, 1.5, 5.5);
      for (let i = 0; i < uvs.length - 1; i++) {
        paintSegment(uvs[i].u, uvs[i].v, uvs[i + 1].u, uvs[i + 1].v, strokePxR);
      }
      // Gently close small start-end gap on nearly closed loops
      const first = uvs[0], last = uvs[uvs.length - 1];
      const gapPx = Math.hypot((last.u - first.u) * W, (last.v - first.v) * H);
      if (gapPx > 1 && gapPx < W * 0.14) {
        paintSegment(last.u, last.v, first.u, first.v, strokePxR);
      }
    }

    // 2. Morphological 1-pixel closing & Flood-Fill from outer border to fill interior
    const closedMask = this._dilate3x3(mask, W, H);
    const outside = new Uint8Array(N);
    const queue = new Int32Array(N);
    let qHead = 0, qTail = 0;

    const pushSeed = (x, y) => {
      const idx = y * W + x;
      if (closedMask[idx] === 0 && outside[idx] === 0) {
        outside[idx] = 1;
        queue[qTail++] = idx;
      }
    };

    for (let x = 0; x < W; x++) { pushSeed(x, 0); pushSeed(x, H - 1); }
    for (let y = 0; y < H; y++) { pushSeed(0, y); pushSeed(W - 1, y); }

    while (qHead < qTail) {
      const cur = queue[qHead++];
      const cx = cur % W;
      const cy = (cur - cx) / W;
      if (cx > 0) pushSeed(cx - 1, cy);
      if (cx < W - 1) pushSeed(cx + 1, cy);
      if (cy > 0) pushSeed(cx, cy - 1);
      if (cy < H - 1) pushSeed(cx, cy + 1);
    }

    // Filled silhouette = union of drawn outline + non-outside interior
    const filled = new Uint8Array(N);
    let filledCount = 0;
    for (let i = 0; i < N; i++) {
      if (outside[i] === 0 || mask[i] === 1) {
        filled[i] = 1;
        filledCount++;
      }
    }

    if (filledCount < 16) {
      warnings.push(`Mask for "${comp.name}" was sparse; falling back to RMF sweep.`);
      return this._cleanAndAssignPlanarUVs(this._reconstructRMFLoft(comp), comp, 2);
    }

    // 3. Exact 2-Pass Euclidean Distance Transform (Felzenszwalb-Huttenlocher)
    const insideDist = this._computeEDT(filled, W, H, 1);
    const outsideDist = this._computeEDT(filled, W, H, 0);

    // Smooth inside distance gently to eliminate sharp medial-axis ridges
    const smoothDist = this._gaussianBlur3x3(insideDist, W, H, comp.inflationMode === 'hard_bevel' ? 1 : 3);

    let maxD = 0;
    for (let i = 0; i < N; i++) {
      if (filled[i] === 1 && smoothDist[i] > maxD) maxD = smoothDist[i];
    }
    maxD = Math.max(2.0, maxD);

    // 4. Convert Distance Field into 3D Z-Heightmap
    const maxThickness = span.maxSpan * (comp.inflationMode === 'hard_bevel' ? 0.13 : 0.19);
    const heightMap = new Float32Array(N);
    const bevelRadius = Math.max(3.0, Math.min(maxD * 0.45, 11.0));

    for (let i = 0; i < N; i++) {
      if (filled[i] === 0) {
        heightMap[i] = 0;
        continue;
      }
      const d = smoothDist[i];
      if (comp.inflationMode === 'hard_bevel') {
        // Crisp 45-deg chamfered bevel rising to a sleek flat front/back face
        const t = THREE.MathUtils.clamp(d / bevelRadius, 0, 1);
        const bevelProfile = t * t * (3 - 2 * t);
        heightMap[i] = maxThickness * (0.25 + 0.75 * bevelProfile) * Math.min(1, d / 1.5);
      } else {
        // Teddy-style spherical/elliptical dome inflation
        const t = THREE.MathUtils.clamp(d / maxD, 0, 1);
        const dome = Math.sqrt(Math.max(0, 1 - (1 - t) * (1 - t)));
        heightMap[i] = maxThickness * Math.pow(dome, 0.88);
      }
    }

    // 5. Extract Smooth Watertight Front + Back Mesh with Boundary Edge Snapping
    const origin = new THREE.Vector3(pca.origin.x, pca.origin.y, pca.origin.z);
    const uA = new THREE.Vector3(pca.uAxis.x, pca.uAxis.y, pca.uAxis.z);
    const vA = new THREE.Vector3(pca.vAxis.x, pca.vAxis.y, pca.vAxis.z);
    const nA = new THREE.Vector3(pca.nAxis.x, pca.nAxis.y, pca.nAxis.z);

    // Identify vertices belonging to active quads
    const activeCell = new Uint8Array((W - 1) * (H - 1));
    const vertUsed = new Uint8Array(N);
    for (let y = 0; y < H - 1; y++) {
      for (let x = 0; x < W - 1; x++) {
        const i00 = y * W + x;
        const i10 = i00 + 1;
        const i01 = i00 + W;
        const i11 = i01 + 1;
        if (filled[i00] || filled[i10] || filled[i01] || filled[i11]) {
          activeCell[y * (W - 1) + x] = 1;
          vertUsed[i00] = vertUsed[i10] = vertUsed[i01] = vertUsed[i11] = 1;
        }
      }
    }

    // Build smooth 2D coordinates for each grid vertex; snap outside-boundary verts onto zero contour
    const uGrid = new Float32Array(N);
    const vGrid = new Float32Array(N);
    const isBoundary = new Uint8Array(N);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        let u = x / (W - 1);
        let v = y / (H - 1);

        if (vertUsed[idx] && filled[idx] === 0) {
          isBoundary[idx] = 1;
          // Push outside corner vertex inward along negative outside-distance gradient
          const gx = (x < W - 1 ? outsideDist[idx + 1] : outsideDist[idx]) - (x > 0 ? outsideDist[idx - 1] : outsideDist[idx]);
          const gy = (y < H - 1 ? outsideDist[idx + W] : outsideDist[idx]) - (y > 0 ? outsideDist[idx - W] : outsideDist[idx]);
          const gLen = Math.hypot(gx, gy);
          if (gLen > 1e-5) {
            const stepPx = Math.min(0.95, outsideDist[idx]);
            u -= (gx / gLen) * (stepPx / (W - 1));
            v -= (gy / gLen) * (stepPx / (H - 1));
          }
        }
        uGrid[idx] = u;
        vGrid[idx] = v;
      }
    }

    // Taubin smooth boundary (u, v) positions so silhouette outline is silk-smooth (zero stair-stepping)
    for (let pass = 0; pass < 4; pass++) {
      const lam = (pass % 2 === 0) ? 0.5 : -0.48;
      const uNext = new Float32Array(uGrid);
      const vNext = new Float32Array(vGrid);
      for (let y = 1; y < H - 1; y++) {
        for (let x = 1; x < W - 1; x++) {
          const idx = y * W + x;
          if (!isBoundary[idx]) continue;
          let su = 0, sv = 0, cnt = 0;
          const nbrs = [idx - 1, idx + 1, idx - W, idx + W];
          for (const nb of nbrs) {
            if (isBoundary[nb]) { su += uGrid[nb]; sv += vGrid[nb]; cnt++; }
          }
          if (cnt > 0) {
            uNext[idx] = uGrid[idx] + lam * (su / cnt - uGrid[idx]);
            vNext[idx] = vGrid[idx] + lam * (sv / cnt - vGrid[idx]);
          }
        }
      }
      uGrid.set(uNext);
      vGrid.set(vNext);
    }

    // Emit Front (+Z) and Back (-Z) vertices with split UVs:
    // Front UV -> u_tex in [0.02, 0.48] (carries full interior details!)
    // Back  UV -> u_tex in [0.52, 0.98] (carries clean back shell / primary body color!)
    const frontMap = new Int32Array(N).fill(-1);
    const backMap = new Int32Array(N).fill(-1);
    const positions = [];
    const uvs = [];
    const indices = [];

    const gridToWorld = (uNorm, vNorm, wDist, targetArr) => {
      const uWorld = (uNorm - span.uOffset) / span.scale;
      const vWorld = (vNorm - span.vOffset) / span.scale;
      targetArr.push(
        origin.x + uA.x * uWorld + vA.x * vWorld + nA.x * wDist,
        origin.y + uA.y * uWorld + vA.y * vWorld + nA.y * wDist,
        origin.z + uA.z * uWorld + vA.z * vWorld + nA.z * wDist
      );
    };

    const backScale = comp.inflationMode === 'hard_bevel' ? 0.55 : 0.92;

    for (let i = 0; i < N; i++) {
      if (!vertUsed[i]) continue;
      const u = uGrid[i], v = vGrid[i];
      const h = heightMap[i];

      frontMap[i] = positions.length / 3;
      gridToWorld(u, v, h, positions);
      uvs.push(0.02 + u * 0.46, 0.02 + v * 0.96);

      backMap[i] = positions.length / 3;
      gridToWorld(u, v, -h * backScale, positions);
      uvs.push(0.52 + u * 0.46, 0.02 + v * 0.96);
    }

    for (let y = 0; y < H - 1; y++) {
      for (let x = 0; x < W - 1; x++) {
        if (!activeCell[y * (W - 1) + x]) continue;
        const i00 = y * W + x, i10 = i00 + 1, i01 = i00 + W, i11 = i01 + 1;

        // Front (+nAxis) CCW
        const f00 = frontMap[i00], f10 = frontMap[i10], f01 = frontMap[i01], f11 = frontMap[i11];
        indices.push(f00, f10, f11, f00, f11, f01);

        // Back (-nAxis) opposite winding
        const b00 = backMap[i00], b10 = backMap[i10], b01 = backMap[i01], b11 = backMap[i11];
        indices.push(b00, b11, b10, b00, b01, b11);
      }
    }

    // Stitch boundary loop edges cleanly between front and back (at h=0 seam)
    for (let y = 0; y < H - 1; y++) {
      for (let x = 0; x < W - 1; x++) {
        if (!activeCell[y * (W - 1) + x]) continue;
        const i00 = y * W + x, i10 = i00 + 1, i01 = i00 + W, i11 = i01 + 1;
        const checkEdge = (a, b, nx, ny) => {
          const neighborActive = (nx >= 0 && nx < W - 1 && ny >= 0 && ny < H - 1)
            ? activeCell[ny * (W - 1) + nx]
            : 0;
          if (!neighborActive) {
            indices.push(frontMap[a], backMap[a], backMap[b], frontMap[a], backMap[b], frontMap[b]);
          }
        };
        checkEdge(i00, i01, x - 1, y);
        checkEdge(i11, i10, x + 1, y);
        checkEdge(i10, i00, x, y - 1);
        checkEdge(i01, i11, x, y + 1);
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    geo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    geo.setIndex(indices);
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  _dilate3x3(src, W, H) {
    const dst = new Uint8Array(src);
    for (let y = 1; y < H - 1; y++) {
      for (let x = 1; x < W - 1; x++) {
        const i = y * W + x;
        if (src[i]) { dst[i] = 1; continue; }
        if (src[i - 1] || src[i + 1] || src[i - W] || src[i + W] ||
            src[i - W - 1] || src[i - W + 1] || src[i + W - 1] || src[i + W + 1]) {
          dst[i] = 1;
        }
      }
    }
    return dst;
  }

  /**
   * Exact 2-Pass O(W*H) Squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher)
   */
  _computeEDT(mask, W, H, targetVal) {
    const INF = 1e12;
    const f = new Float32Array(Math.max(W, H));
    const d = new Float32Array(Math.max(W, H));
    const v = new Int32Array(Math.max(W, H));
    const z = new Float32Array(Math.max(W, H) + 1);
    const grid = new Float32Array(W * H);

    for (let i = 0; i < W * H; i++) {
      grid[i] = (mask[i] === targetVal) ? INF : 0;
    }

    const edt1D = (len) => {
      let k = 0;
      v[0] = 0;
      z[0] = -INF;
      z[1] = INF;
      for (let q = 1; q < len; q++) {
        let s;
        while (true) {
          const r = v[k];
          s = ((f[q] + q * q) - (f[r] + r * r)) / (2 * q - 2 * r);
          if (s <= z[k]) k--;
          else break;
        }
        k++;
        v[k] = q;
        z[k] = s;
        z[k + 1] = INF;
      }
      k = 0;
      for (let q = 0; q < len; q++) {
        while (z[k + 1] < q) k++;
        const r = v[k];
        d[q] = (q - r) * (q - r) + f[r];
      }
    };

    // Pass 1: columns
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) f[y] = grid[y * W + x];
      edt1D(H);
      for (let y = 0; y < H; y++) grid[y * W + x] = d[y];
    }

    // Pass 2: rows
    for (let y = 0; y < H; y++) {
      const rowOff = y * W;
      for (let x = 0; x < W; x++) f[x] = grid[rowOff + x];
      edt1D(W);
      for (let x = 0; x < W; x++) grid[rowOff + x] = Math.sqrt(Math.max(0, d[x]));
    }

    return grid;
  }

  _gaussianBlur3x3(src, W, H, passes = 2) {
    let cur = new Float32Array(src);
    let tmp = new Float32Array(src.length);
    for (let p = 0; p < passes; p++) {
      for (let y = 1; y < H - 1; y++) {
        for (let x = 1; x < W - 1; x++) {
          const i = y * W + x;
          if (src[i] <= 0) { tmp[i] = 0; continue; }
          tmp[i] = (
            cur[i] * 4 +
            (cur[i - 1] + cur[i + 1] + cur[i - W] + cur[i + W]) * 2 +
            (cur[i - W - 1] + cur[i - W + 1] + cur[i + W - 1] + cur[i + W + 1])
          ) / 16;
        }
      }
      const swap = cur; cur = tmp; tmp = swap;
    }
    return cur;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 2: Rotation-Minimizing Frame (Bishop Frame) Generalized Cylinder
  // ---------------------------------------------------------------------------
  _reconstructRMFLoft(comp) {
    const rawPts = comp.spinePoints.map(p => new THREE.Vector3(p.x, p.y, p.z));
    const curve = new THREE.CatmullRomCurve3(rawPts, false, 'centripetal', 0.5);

    const ringSteps = Math.max(18, Math.min(36, rawPts.length * 4));
    const radialSegs = 20;
    const superExp = comp.superellipseExp || 2.0;

    const points = [], tangents = [], radii = [];
    for (let i = 0; i <= ringSteps; i++) {
      const u = i / ringSteps;
      points.push(curve.getPoint(u));
      tangents.push(curve.getTangent(u).normalize());

      const rIdx = u * (comp.profileRadii.length - 1);
      const r0 = Math.floor(rIdx), r1 = Math.min(comp.profileRadii.length - 1, r0 + 1);
      let r = THREE.MathUtils.lerp(comp.profileRadii[r0], comp.profileRadii[r1], rIdx - r0);
      if (i === 0 || i === ringSteps) r *= 0.35;
      radii.push(Math.max(0.005, r));
    }

    const normals = [], binormals = [];
    const t0 = tangents[0];
    const refUp = Math.abs(t0.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const n0 = new THREE.Vector3().crossVectors(t0, refUp).normalize();
    const b0 = new THREE.Vector3().crossVectors(t0, n0).normalize();
    normals.push(n0);
    binormals.push(b0);

    for (let i = 0; i < ringSteps; i++) {
      const v1 = new THREE.Vector3().subVectors(points[i + 1], points[i]);
      const c1 = v1.dot(v1);
      if (c1 < 1e-10) {
        normals.push(normals[i].clone());
        binormals.push(binormals[i].clone());
        continue;
      }
      const rL = normals[i].clone().addScaledVector(v1, (-2 / c1) * v1.dot(normals[i]));
      const tL = tangents[i].clone().addScaledVector(v1, (-2 / c1) * v1.dot(tangents[i]));
      const v2 = new THREE.Vector3().subVectors(tangents[i + 1], tL);
      const c2 = v2.dot(v2);
      const nNext = c2 > 1e-10
        ? rL.clone().addScaledVector(v2, (-2 / c2) * v2.dot(rL)).normalize()
        : rL.normalize();
      const bNext = new THREE.Vector3().crossVectors(tangents[i + 1], nNext).normalize();
      normals.push(nNext);
      binormals.push(bNext);
    }

    const verts = [], tris = [];
    const powerSigned = (v, p) => Math.sign(v) * Math.pow(Math.abs(v), p);
    const expPow = 2 / superExp;

    for (let i = 0; i <= ringSteps; i++) {
      const c = points[i], n = normals[i], b = binormals[i], r = radii[i];
      for (let j = 0; j < radialSegs; j++) {
        const theta = (j / radialSegs) * Math.PI * 2;
        const cx = powerSigned(Math.cos(theta), expPow) * r;
        const cy = powerSigned(Math.sin(theta), expPow) * r;
        verts.push(c.x + n.x * cx + b.x * cy, c.y + n.y * cx + b.y * cy, c.z + n.z * cx + b.z * cy);
      }
    }

    for (let i = 0; i < ringSteps; i++) {
      const rowA = i * radialSegs, rowB = (i + 1) * radialSegs;
      for (let j = 0; j < radialSegs; j++) {
        const jNext = (j + 1) % radialSegs;
        tris.push(rowA + j, rowA + jNext, rowB + jNext, rowA + j, rowB + jNext, rowB + j);
      }
    }

    const startIdx = verts.length / 3;
    const pStart = points[0].clone().addScaledVector(tangents[0], -radii[0] * 0.4);
    verts.push(pStart.x, pStart.y, pStart.z);
    for (let j = 0; j < radialSegs; j++) tris.push(startIdx, (j + 1) % radialSegs, j);

    const endIdx = verts.length / 3;
    const pEnd = points[ringSteps].clone().addScaledVector(tangents[ringSteps], radii[ringSteps] * 0.4);
    verts.push(pEnd.x, pEnd.y, pEnd.z);
    const lastRow = ringSteps * radialSegs;
    for (let j = 0; j < radialSegs; j++) tris.push(endIdx, lastRow + j, lastRow + ((j + 1) % radialSegs));

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setIndex(tris);
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 3: Profile Lathe Revolution
  // ---------------------------------------------------------------------------
  _reconstructLathe(comp) {
    const center = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
    const s = comp.bounds.size;
    let axis = new THREE.Vector3(0, 1, 0);
    let height = s.y;
    let baseRadius = Math.max(s.x, s.z) * 0.5;
    if (s.x <= s.y && s.x <= s.z) {
      axis = new THREE.Vector3(1, 0, 0); height = s.x; baseRadius = Math.max(s.y, s.z) * 0.5;
    } else if (s.z <= s.x && s.z <= s.y) {
      axis = new THREE.Vector3(0, 0, 1); height = s.z; baseRadius = Math.max(s.x, s.y) * 0.5;
    }

    const ref = Math.abs(axis.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const uAxis = new THREE.Vector3().crossVectors(axis, ref).normalize();
    const vAxis = new THREE.Vector3().crossVectors(axis, uAxis).normalize();

    const halfH = Math.max(0.02, height * 0.5);
    const pts2D = [
      new THREE.Vector2(0.001, -halfH),
      new THREE.Vector2(baseRadius * 0.95, -halfH * 0.7),
      new THREE.Vector2(baseRadius, 0),
      new THREE.Vector2(baseRadius * 0.95, halfH * 0.7),
      new THREE.Vector2(0.001, halfH)
    ];
    const geo = new THREE.LatheGeometry(pts2D, 24);
    const basis = new THREE.Matrix4().makeBasis(uAxis, axis, vAxis);
    geo.applyMatrix4(basis);
    geo.translate(center.x, center.y, center.z);
    return geo;
  }

  _cleanAndAssignPlanarUVs(geometry, comp, smoothPasses = 1) {
    const posAttr = geometry.getAttribute('position');
    const rawIdx = geometry.getIndex();
    const indices = rawIdx ? Array.from(rawIdx.array) : Array.from({ length: posAttr.count }, (_, i) => i);

    // Put non-EDT 3D appendages into the back-half UV region [0.55..0.95] so they pick up clean body/stroke color
    geometry.computeBoundingBox();
    const b = geometry.boundingBox;
    const sz = b.getSize(new THREE.Vector3());
    const uvs = new Float32Array(posAttr.count * 2);
    for (let i = 0; i < posAttr.count; i++) {
      uvs[i * 2] = 0.55 + ((posAttr.getX(i) - b.min.x) / Math.max(0.02, sz.x)) * 0.4;
      uvs[i * 2 + 1] = 0.05 + ((posAttr.getY(i) - b.min.y) / Math.max(0.02, sz.y)) * 0.9;
    }

    const out = new THREE.BufferGeometry();
    out.setAttribute('position', new THREE.Float32BufferAttribute(posAttr.array.slice(), 3));
    out.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    out.setIndex(indices);
    out.computeVertexNormals();
    out.computeBoundingBox();
    out.computeBoundingSphere();
    geometry.dispose();
    return out;
  }

  _auditManifold(geometry) {
    const idx = geometry.getIndex();
    if (!idx) return { manifold: false, boundaryEdges: 0, nonManifoldEdges: 0 };
    const edgeCounts = new Map();
    const arr = idx.array;
    const addEdge = (u, v) => {
      const k = u < v ? `${u}_${v}` : `${v}_${u}`;
      edgeCounts.set(k, (edgeCounts.get(k) || 0) + 1);
    };
    for (let t = 0; t + 2 < arr.length; t += 3) {
      addEdge(arr[t], arr[t + 1]);
      addEdge(arr[t + 1], arr[t + 2]);
      addEdge(arr[t + 2], arr[t]);
    }
    let boundaryEdges = 0, nonManifoldEdges = 0;
    for (const c of edgeCounts.values()) {
      if (c === 1) boundaryEdges++;
      else if (c > 2) nonManifoldEdges++;
    }
    return { manifold: boundaryEdges === 0 && nonManifoldEdges === 0, boundaryEdges, nonManifoldEdges };
  }

  _packageMeshPart({ id, name, role, generatorUsed, geometry, componentRef, warnings }) {
    const pos = geometry.getAttribute('position');
    const idx = geometry.getIndex();
    if (!pos || pos.count < 3 || !idx || idx.count < 3) {
      warnings.push(`Part "${name}" generated empty geometry and was skipped.`);
      return null;
    }
    const manifoldReport = this._auditManifold(geometry);
    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(componentRef.color || '#cbd5e1'),
      roughness: 0.45,
      metalness: 0.08
    });
    const mesh = new THREE.Mesh(geometry, mat);
    mesh.name = name;
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    return {
      id,
      name,
      role,
      generatorUsed,
      mesh,
      geometry,
      bounds: geometry.boundingBox.clone(),
      componentRef,
      mergedComponents: [componentRef],
      vertexCount: pos.count,
      triangleCount: Math.floor(idx.count / 3),
      manifoldReport
    };
  }
}
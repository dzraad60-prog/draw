import * as THREE from 'three';

const yieldFrame = () => new Promise(resolve => requestAnimationFrame(resolve));

/**
 * ReconstructionEngine (Stage 2 — Reconstruction)
 * -----------------------------------------------
 * Converts Stage 1 volumetric blueprints + raw 3D strokes into clean,
 * watertight, manifold 3D triangle meshes using a background Web Worker
 * for SDF Surface Nets + Taubin smoothing, plus RMF Loft, Lathe/Shell,
 * and Planar Bevel Extrusion.
 */
export class ReconstructionEngine {
  constructor() {
    this.stage = 2;
    this.stageName = 'Reconstruction';
    this._worker = null;
    this._wid = 0;
    this._pending = new Map();
  }

  getToolDeclaration() {
    return {
      name: 'submit_reconstruction_plan',
      description:
        'Provide exact geometric reconstruction parameters for each Stage 1 component so the mesh engine builds clean, connected, watertight 3D topology.',
      parameters: {
        type: 'OBJECT',
        properties: {
          overallNotes: {
            type: 'STRING',
            description: 'Notes on structural connectivity, surface continuity, and silhouette preservation.'
          },
          partPlans: {
            type: 'ARRAY',
            items: {
              type: 'OBJECT',
              properties: {
                componentId: { type: 'STRING' },
                generator: {
                  type: 'STRING',
                  enum: ['sdf_marching_cubes', 'rmf_loft', 'lathe_revolve', 'shell_revolve', 'bevel_extrude']
                },
                blendSmoothness: {
                  type: 'NUMBER',
                  description: 'SDF smooth-min blend radius in meters (0.01 to 0.08) for organic transitions.'
                },
                crossSectionAspect: {
                  type: 'NUMBER',
                  description: 'Width/depth aspect ratio of cross-section (0.4 to 2.5).'
                },
                superellipseExp: {
                  type: 'NUMBER',
                  description: '2.0 = circular/organic, 4.0-6.0 = chamfered box/mechanical.'
                },
                bevelRatio: {
                  type: 'NUMBER',
                  description: 'Bevel width fraction (0.05 to 0.3) for extruded hard-surface parts.'
                },
                smoothingPasses: {
                  type: 'NUMBER',
                  description: 'Taubin shrink-free smoothing iterations (0 to 8).'
                },
                latheProfile: {
                  type: 'ARRAY',
                  items: { type: 'NUMBER' },
                  description: 'Normalized radial multipliers [0.05..1.2] from bottom to top for lathe_revolve / shell_revolve.'
                }
              },
              required: ['componentId', 'generator']
            }
          }
        },
        required: ['partPlans']
      }
    };
  }

  // ---------------------------------------------------------------------------
  // Main Entry Point
  // ---------------------------------------------------------------------------
  async process(input, context = {}) {
    const warnings = [];
    const errors = [];
    const onProgress = context.onProgress || (() => {});

    try {
      const { blueprint, aiClient = null, mode = 'gemini4-live' } = input || {};
      if (!blueprint || !Array.isArray(blueprint.components) || blueprint.components.length === 0) {
        errors.push('Invalid or empty RecognitionBlueprint supplied to ReconstructionEngine.');
        return this._fail(errors, warnings);
      }

      let aiPlanMap = new Map();
      if (mode === 'gemini4-live') {
        if (!aiClient) {
          errors.push('Gemini 4 Live client missing in gemini4-live mode.');
          return this._fail(errors, warnings);
        }
        onProgress(0.12, 'Stage 2/5 — Consulting Gemini 4 Live for topology & surface plan...');
        try {
          const planRes = await this._queryGeminiReconstructionPlan(aiClient, blueprint);
          const plans = planRes?.args?.partPlans || [];
          for (const p of plans) {
            if (p.componentId) aiPlanMap.set(p.componentId, p);
          }
        } catch (aiErr) {
          warnings.push(`Gemini 4 Live Stage 2 tool skipped (${aiErr.message}); using Stage 1 AI blueprint parameters.`);
        }
      }

      onProgress(0.25, 'Stage 2/5 — Bridging structural connections...');
      this._snapConnectedEndpoints(blueprint);

      const rootGroup = new THREE.Group();
      rootGroup.name = blueprint.label || 'ReconstructedObject';

      const parts = [];
      const sdfGroups = new Map();
      const individualComps = [];

      for (const comp of blueprint.components) {
        const plan = aiPlanMap.get(comp.id) || {};
        const gen = plan.generator || comp.generatorHint || 'sdf_marching_cubes';
        const compWithPlan = { ...comp, _plan: { ...plan, generator: gen } };

        if (gen === 'sdf_marching_cubes' && comp.blendGroup) {
          if (!sdfGroups.has(comp.blendGroup)) sdfGroups.set(comp.blendGroup, []);
          sdfGroups.get(comp.blendGroup).push(compWithPlan);
        } else {
          individualComps.push(compWithPlan);
        }
      }

      const totalJobs = sdfGroups.size + individualComps.length;
      let completedJobs = 0;

      // 1. Fused SDF Blend Groups (executed off-thread in Surface Nets Web Worker)
      for (const [groupName, groupComps] of sdfGroups.entries()) {
        onProgress(
          0.3 + (completedJobs / Math.max(1, totalJobs)) * 0.55,
          `Stage 2/5 — Extracting fused SDF manifold "${groupName}"...`
        );

        const smoothPasses = Math.max(1, Math.min(6, Math.round(groupComps[0]._plan.smoothingPasses ?? 3)));
        let geo = await this._reconstructSDFGroupWorker(groupComps, smoothPasses, warnings);
        geo = this._cleanAndRepairGeometry(geo, { smoothPasses: 0, forceOutward: true });

        const primary = groupComps.find(c => c.role === 'core') || groupComps[0];
        const part = this._packageMeshPart({
          id: `sdf_${groupName}`,
          name: groupName,
          role: primary.role,
          generatorUsed: 'sdf_marching_cubes',
          geometry: geo,
          componentRef: primary,
          mergedComponents: groupComps,
          warnings
        });

        if (part) {
          parts.push(part);
          rootGroup.add(part.mesh);
        }
        completedJobs++;
        await yieldFrame();
      }

      // 2. Individual Structural Components
      for (const comp of individualComps) {
        const gen = comp._plan.generator;
        onProgress(
          0.3 + (completedJobs / Math.max(1, totalJobs)) * 0.55,
          `Stage 2/5 — Building "${comp.name}" via ${gen}...`
        );

        let geo;
        let defaultSmooth = 2;

        if (gen === 'rmf_loft') {
          geo = this._reconstructRMFLoft(comp, comp._plan);
          defaultSmooth = 1;
        } else if (gen === 'lathe_revolve' || gen === 'shell_revolve') {
          geo = this._reconstructLathe(comp, comp._plan, gen === 'shell_revolve');
          defaultSmooth = 1;
        } else if (gen === 'bevel_extrude') {
          geo = this._reconstructBevelExtrude(comp, comp._plan, warnings);
          defaultSmooth = 0;
        } else {
          const passesW = Math.max(1, Math.min(6, Math.round(comp._plan.smoothingPasses ?? 3)));
          geo = await this._reconstructSDFGroupWorker([comp], passesW, warnings);
          defaultSmooth = 0;
        }

        const passes = gen === 'sdf_marching_cubes'
          ? 0
          : Math.max(0, Math.min(6, Math.round(comp._plan.smoothingPasses ?? defaultSmooth)));
        geo = this._cleanAndRepairGeometry(geo, { smoothPasses: passes, forceOutward: true });

        const part = this._packageMeshPart({
          id: comp.id,
          name: comp.name,
          role: comp.role,
          generatorUsed: gen,
          geometry: geo,
          componentRef: comp,
          mergedComponents: [comp],
          warnings
        });

        if (part) {
          parts.push(part);
          rootGroup.add(part.mesh);
        }
        completedJobs++;
        await yieldFrame();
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
        if (p.triangleCount < 4) {
          errors.push(`Part "${p.name}" has degenerate triangle count (${p.triangleCount}).`);
        }
      }

      if (errors.length > 0) {
        return this._fail(errors, warnings);
      }

      onProgress(1.0, 'Stage 2/5 — Manifold 3D geometry reconstruction complete.');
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

  async _queryGeminiReconstructionPlan(aiClient, blueprint) {
    const compactComps = blueprint.components.map(c => ({
      id: c.id,
      name: c.name,
      role: c.role,
      generatorHint: c.generatorHint,
      blendGroup: c.blendGroup,
      size: c.bounds.size,
      superellipseExp: c.superellipseExp,
      closedLoop: c.closedLoop
    }));

    const prompt = [
      'STAGE 2 — 3D SURFACE RECONSTRUCTION PLANNING.',
      `Object: "${blueprint.label}" (${blueprint.category}).`,
      `Components: ${JSON.stringify(compactComps)}`,
      `Connections: ${JSON.stringify(blueprint.connections || [])}`,
      '',
      'Choose the optimal surface reconstruction generator and parameters per component:',
      '- sdf_marching_cubes: continuous organic bodies, overlapping fused volumes.',
      '- rmf_loft: limbs, tails, horns, necks, pipes, curved fruits (banana), curved arms/tentacles.',
      '- lathe_revolve: solid radially symmetric parts (wheels, vases, domes, lamps).',
      '- shell_revolve: hollow open-top vessels (cups, bowls, hats, helmets).',
      '- bevel_extrude: planar mechanical plates, wings, blades, furniture panels.',
      'Invoke submit_reconstruction_plan with valid JSON arguments now.'
    ].join('\n');

    return aiClient.invokeStageTool('submit_reconstruction_plan', prompt, [], 25000);
  }

  _snapConnectedEndpoints(blueprint) {
    const byId = new Map(blueprint.components.map(c => [c.id, c]));
    for (const conn of blueprint.connections || []) {
      const parent = byId.get(conn.parentId);
      const child = byId.get(conn.childId);
      if (!parent || !child || !child.spinePoints?.length) continue;

      const anchor = conn.anchorWorld
        ? new THREE.Vector3(conn.anchorWorld.x, conn.anchorWorld.y, conn.anchorWorld.z)
        : new THREE.Vector3(parent.bounds.center.x, parent.bounds.center.y, parent.bounds.center.z);

      const first = new THREE.Vector3(child.spinePoints[0].x, child.spinePoints[0].y, child.spinePoints[0].z);
      const last = new THREE.Vector3(
        child.spinePoints[child.spinePoints.length - 1].x,
        child.spinePoints[child.spinePoints.length - 1].y,
        child.spinePoints[child.spinePoints.length - 1].z
      );

      const distFirst = first.distanceTo(anchor);
      const distLast = last.distanceTo(anchor);
      const minD = Math.min(distFirst, distLast);
      const maxParentR = Math.max(parent.bounds.size.x, parent.bounds.size.y, parent.bounds.size.z) * 0.55;

      if (minD > maxParentR * 0.75 && minD < maxParentR * 2.2) {
        const targetVec = distFirst <= distLast ? first : last;
        const pulled = targetVec.clone().lerp(anchor, 0.45);
        const idx = distFirst <= distLast ? 0 : child.spinePoints.length - 1;
        child.spinePoints[idx] = { x: pulled.x, y: pulled.y, z: pulled.z };
      }
    }
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 1: Background Web Worker SDF + Surface Nets + Taubin Smoothing
  // ---------------------------------------------------------------------------
  _getSDFWorker() {
    if (this._worker) return this._worker;

    function sdfWorkerMain() {
      'use strict';
      self.onmessage = function (e) {
        var d = e.data;
        try {
          var res = runSDF(d);
          self.postMessage({ id: d.id, ok: true, out: res.out }, res.tr);
        } catch (err) {
          self.postMessage({ id: d.id, ok: false, err: String((err && err.message) || err) });
        }
      };

      function smin(a, b, k) {
        if (k <= 0) return Math.min(a, b);
        var h = Math.max(k - Math.abs(a - b), 0) / k;
        return Math.min(a, b) - h * h * k * 0.25;
      }

      function runSDF(d) {
        var primitives = d.primitives;
        if (!primitives || !primitives.length) throw new Error('empty SDF primitives');
        var min = d.min, max = d.max;
        var ext = [Math.max(0.08, max[0] - min[0]), Math.max(0.08, max[1] - min[1]), Math.max(0.08, max[2] - min[2])];
        var maxDim = Math.max(ext[0], ext[1], ext[2]);
        var res = d.res || 30;
        var cell = maxDim / (res - 5);
        var minGridR = cell * 0.72;

        var ox = min[0] - 2 * cell, oy = min[1] - 2 * cell, oz = min[2] - 2 * cell;
        var nx = Math.max(10, Math.min(36, Math.ceil(ext[0] / cell) + 5));
        var ny = Math.max(10, Math.min(36, Math.ceil(ext[1] / cell) + 5));
        var nz = Math.max(10, Math.min(36, Math.ceil(ext[2] / cell) + 5));

        var f = new Float32Array(nx * ny * nz).fill(1000);
        var lim = function (v, n) { return v < 0 ? 0 : (v > n - 1 ? n - 1 : v); };

        for (var p = 0; p < primitives.length; p++) {
          var pr = primitives[p];
          var smoothK = Math.max(0.004, pr.smoothK || 0.03);
          var pad = smoothK + 2 * cell;
          var x0, x1, y0, y1, z0, z1;

          if (pr.type === 'capsule') {
            var rMax = Math.max(pr.rA, pr.rB, minGridR) + pad;
            x0 = lim(Math.floor((Math.min(pr.ax, pr.bx) - rMax - ox) / cell), nx);
            x1 = lim(Math.ceil((Math.max(pr.ax, pr.bx) + rMax - ox) / cell), nx);
            y0 = lim(Math.floor((Math.min(pr.ay, pr.by) - rMax - oy) / cell), ny);
            y1 = lim(Math.ceil((Math.max(pr.ay, pr.by) + rMax - oy) / cell), ny);
            z0 = lim(Math.floor((Math.min(pr.az, pr.bz) - rMax - oz) / cell), nz);
            z1 = lim(Math.ceil((Math.max(pr.az, pr.bz) + rMax - oz) / cell), nz);

            var rA = Math.max(pr.rA, minGridR), rB = Math.max(pr.rB, minGridR);
            var abx = pr.bx - pr.ax, aby = pr.by - pr.ay, abz = pr.bz - pr.az;
            var l2 = abx * abx + aby * aby + abz * abz;
            var asp = pr.aspect || 1.0;

            for (var z = z0; z <= z1; z++) {
              var pz = oz + z * cell;
              for (var y = y0; y <= y1; y++) {
                var py = oy + y * cell;
                var base = nx * (y + ny * z);
                for (var x = x0; x <= x1; x++) {
                  var px = ox + x * cell;
                  var apx = px - pr.ax, apy = py - pr.ay, apz = pz - pr.az;
                  var t = l2 > 1e-12 ? (apx * abx + apy * aby + apz * abz) / l2 : 0;
                  if (t < 0) t = 0; else if (t > 1) t = 1;
                  var dx = apx - abx * t, dy = apy - aby * t, dz = (apz - abz * t) / asp;
                  var dp = Math.sqrt(dx * dx + dy * dy + dz * dz) - (rA + (rB - rA) * t);
                  var q = base + x;
                  f[q] = smin(f[q], dp, smoothK);
                }
              }
            }
          } else {
            var rx = Math.max(pr.rx, minGridR), ry = Math.max(pr.ry, minGridR), rz = Math.max(pr.rz, minGridR);
            x0 = lim(Math.floor((pr.cx - rx - pad - ox) / cell), nx);
            x1 = lim(Math.ceil((pr.cx + rx + pad - ox) / cell), nx);
            y0 = lim(Math.floor((pr.cy - ry - pad - oy) / cell), ny);
            y1 = lim(Math.ceil((pr.cy + ry + pad - oy) / cell), ny);
            z0 = lim(Math.floor((pr.cz - rz - pad - oz) / cell), nz);
            z1 = lim(Math.ceil((pr.cz + rz + pad - oz) / cell), nz);

            for (var z = z0; z <= z1; z++) {
              var pz = oz + z * cell;
              for (var y = y0; y <= y1; y++) {
                var py = oy + y * cell;
                var base = nx * (y + ny * z);
                for (var x = x0; x <= x1; x++) {
                  var px = ox + x * cell;
                  var qx = (px - pr.cx) / rx, qy = (py - pr.cy) / ry, qz = (pz - pr.cz) / rz;
                  var k0 = Math.sqrt(qx * qx + qy * qy + qz * qz);
                  var dp;
                  if (k0 < 1e-6) dp = -Math.min(rx, ry, rz);
                  else {
                    var k1 = Math.sqrt((qx / rx) * (qx / rx) + (qy / ry) * (qy / ry) + (qz / rz) * (qz / rz));
                    dp = k0 * (k0 - 1.0) / Math.max(1e-6, k1);
                  }
                  var q = base + x;
                  f[q] = smin(f[q], dp, smoothK);
                }
              }
            }
          }
        }

        // Surface Nets dual vertex placement
        var cellV = new Int32Array(nx * ny * nz).fill(-1);
        var pos = [], vc = 0, vals = new Float32Array(8);
        var i, j, k;
        for (k = 0; k < nz - 1; k++) {
          for (j = 0; j < ny - 1; j++) {
            for (i = 0; i < nx - 1; i++) {
              var mask = 0, c8;
              for (c8 = 0; c8 < 8; c8++) {
                var v = f[(i + (c8 & 1)) + nx * ((j + ((c8 >> 1) & 1)) + ny * (k + ((c8 >> 2) & 1)))];
                vals[c8] = v;
                if (v < 0) mask |= (1 << c8);
              }
              if (mask === 0 || mask === 255) continue;
              var sx = 0, sy = 0, sz = 0, ne = 0;
              for (c8 = 0; c8 < 8; c8++) {
                for (var bit = 0; bit < 3; bit++) {
                  if (c8 & (1 << bit)) continue;
                  var c9 = c8 | (1 << bit);
                  if (((mask >> c8) & 1) === ((mask >> c9) & 1)) continue;
                  var t = vals[c8] / (vals[c8] - vals[c9]);
                  sx += (c8 & 1) + ((c9 & 1) - (c8 & 1)) * t;
                  sy += ((c8 >> 1) & 1) + (((c9 >> 1) & 1) - ((c8 >> 1) & 1)) * t;
                  sz += ((c8 >> 2) & 1) + (((c9 >> 2) & 1) - ((c8 >> 2) & 1)) * t;
                  ne++;
                }
              }
              pos.push(ox + (i + sx / ne) * cell, oy + (j + sy / ne) * cell, oz + (k + sz / ne) * cell);
              cellV[i + nx * (j + ny * k)] = vc++;
            }
          }
        }

        var tri = [];
        function cid(p) {
          return (p[0] < 0 || p[1] < 0 || p[2] < 0 || p[0] > nx - 2 || p[1] > ny - 2 || p[2] > nz - 2)
            ? -1
            : cellV[p[0] + nx * (p[1] + ny * p[2])];
        }

        for (k = 0; k < nz; k++) {
          for (j = 0; j < ny; j++) {
            for (i = 0; i < nx; i++) {
              var inside = f[i + nx * (j + ny * k)] < 0;
              for (var ax = 0; ax < 3; ax++) {
                var x1 = i + (ax === 0 ? 1 : 0), y1 = j + (ax === 1 ? 1 : 0), z1 = k + (ax === 2 ? 1 : 0);
                if (x1 >= nx || y1 >= ny || z1 >= nz || inside === (f[x1 + nx * (y1 + ny * z1)] < 0)) continue;
                var bI = (ax + 1) % 3, cI = (ax + 2) % 3, pArr = [i, j, k];
                var qQuad = [[0, 0], [1, 0], [1, 1], [0, 1]].map(function (o2) {
                  var pp = pArr.slice();
                  pp[bI] += o2[0] - 1;
                  pp[cI] += o2[1] - 1;
                  return cid(pp);
                });
                if (qQuad[0] < 0 || qQuad[1] < 0 || qQuad[2] < 0 || qQuad[3] < 0) continue;
                if (!inside) qQuad.reverse();
                tri.push(qQuad[0], qQuad[1], qQuad[2], qQuad[0], qQuad[2], qQuad[3]);
              }
            }
          }
        }

        if (!tri.length) throw new Error('no surface extracted');

        var P = new Float32Array(pos), T = new Uint32Array(tri), nV = P.length / 3, nT = T.length / 3;
        var vol = 0;
        for (i = 0; i < nT; i++) {
          var a0 = T[i * 3] * 3, b0 = T[i * 3 + 1] * 3, c0 = T[i * 3 + 2] * 3;
          vol += P[a0] * (P[b0 + 1] * P[c0 + 2] - P[b0 + 2] * P[c0 + 1]) -
                 P[a0 + 1] * (P[b0] * P[c0 + 2] - P[b0 + 2] * P[c0]) +
                 P[a0 + 2] * (P[b0] * P[c0 + 1] - P[b0 + 1] * P[c0]);
        }
        if (vol < 0) {
          for (i = 0; i < nT; i++) {
            var tmp = T[i * 3 + 1];
            T[i * 3 + 1] = T[i * 3 + 2];
            T[i * 3 + 2] = tmp;
          }
        }

        // Taubin shrink-free smoothing inside worker
        var iters = d.smoothPasses == null ? 3 : d.smoothPasses;
        if (iters > 0) {
          var deg = new Int32Array(nV + 1);
          for (i = 0; i < nT * 3; i++) deg[T[i] + 1] += 2;
          for (i = 0; i < nV; i++) deg[i + 1] += deg[i];
          var fill = new Int32Array(nV), adj = new Int32Array(deg[nV]);
          for (i = 0; i < nT; i++) {
            for (var e = 0; e < 3; e++) {
              var va = T[i * 3 + e], vb = T[i * 3 + (e + 1) % 3], vc2 = T[i * 3 + (e + 2) % 3];
              adj[deg[va] + fill[va]++] = vb;
              adj[deg[va] + fill[va]++] = vc2;
            }
          }
          var Q = new Float32Array(P.length);
          for (var it = 0; it < iters * 2; it++) {
            var lam = (it & 1) ? -0.51 : 0.48;
            for (i = 0; i < nV; i++) {
              var s0 = deg[i], s1 = deg[i + 1], ax2 = 0, ay2 = 0, az2 = 0, cnt = s1 - s0;
              if (cnt === 0) { Q[i * 3] = P[i * 3]; Q[i * 3 + 1] = P[i * 3 + 1]; Q[i * 3 + 2] = P[i * 3 + 2]; continue; }
              for (var m = s0; m < s1; m++) {
                ax2 += P[adj[m] * 3]; ay2 += P[adj[m] * 3 + 1]; az2 += P[adj[m] * 3 + 2];
              }
              Q[i * 3] = P[i * 3] + lam * (ax2 / cnt - P[i * 3]);
              Q[i * 3 + 1] = P[i * 3 + 1] + lam * (ay2 / cnt - P[i * 3 + 1]);
              Q[i * 3 + 2] = P[i * 3 + 2] + lam * (az2 / cnt - P[i * 3 + 2]);
            }
            P.set(Q);
          }
        }

        return { out: { positions: P, indices: T }, tr: [P.buffer, T.buffer] };
      }
    }

    const url = URL.createObjectURL(new Blob(['(' + sdfWorkerMain.toString() + ')();'], { type: 'application/javascript' }));
    this._worker = new Worker(url);
    setTimeout(() => URL.revokeObjectURL(url), 8000);
    this._worker.onmessage = (e) => {
      const m = e.data;
      const p = this._pending.get(m.id);
      if (!p) return;
      this._pending.delete(m.id);
      m.ok ? p.res(m.out) : p.rej(new Error(m.err));
    };
    this._worker.onerror = () => {
      this._pending.forEach(p => p.rej(new Error('SDF Worker error')));
      this._pending.clear();
    };
    return this._worker;
  }

  async _reconstructSDFGroupWorker(components, smoothPasses, warnings) {
    const primitives = [];
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];

    for (const comp of components) {
      const smoothK = THREE.MathUtils.clamp(Number(comp._plan?.blendSmoothness) || 0.035, 0.008, 0.11);
      const spine = comp.spinePoints || [];
      const radii = comp.profileRadii || [];
      const aspect = THREE.MathUtils.clamp(Number(comp._plan?.crossSectionAspect) || 1.0, 0.45, 2.2);

      for (let i = 0; i < spine.length - 1; i++) {
        const a = spine[i], b = spine[i + 1];
        const rA = Math.max(0.012, radii[i] || 0.03);
        const rB = Math.max(0.012, radii[i + 1] || rA);
        const pad = Math.max(rA, rB) + smoothK * 2.0 + 0.03;

        min[0] = Math.min(min[0], a.x - pad, b.x - pad);
        min[1] = Math.min(min[1], a.y - pad, b.y - pad);
        min[2] = Math.min(min[2], a.z - pad, b.z - pad);
        max[0] = Math.max(max[0], a.x + pad, b.x + pad);
        max[1] = Math.max(max[1], a.y + pad, b.y + pad);
        max[2] = Math.max(max[2], a.z + pad, b.z + pad);

        primitives.push({
          type: 'capsule',
          ax: a.x, ay: a.y, az: a.z,
          bx: b.x, by: b.y, bz: b.z,
          rA, rB, smoothK, aspect
        });
      }

      if (comp.role === 'core' || comp.role === 'head' || comp.role === 'shell') {
        const c = comp.bounds.center, s = comp.bounds.size;
        const rx = Math.max(0.025, s.x * 0.42);
        const ry = Math.max(0.025, s.y * 0.42);
        const rz = Math.max(0.025, s.z * 0.42);
        const pad = Math.max(rx, ry, rz) + smoothK * 2.0 + 0.03;

        min[0] = Math.min(min[0], c.x - pad);
        min[1] = Math.min(min[1], c.y - pad);
        min[2] = Math.min(min[2], c.z - pad);
        max[0] = Math.max(max[0], c.x + pad);
        max[1] = Math.max(max[1], c.y + pad);
        max[2] = Math.max(max[2], c.z + pad);

        primitives.push({
          type: 'ellipsoid',
          cx: c.x, cy: c.y, cz: c.z,
          rx, ry, rz, smoothK
        });
      }
    }

    if (primitives.length === 0) {
      warnings.push('SDF group had no primitives; returning empty geometry.');
      return new THREE.BufferGeometry();
    }

    const out = await new Promise((resolve, reject) => {
      const id = ++this._wid;
      const timer = setTimeout(() => {
        this._pending.delete(id);
        reject(new Error('SDF Web Worker timed out'));
      }, 12000);
      this._pending.set(id, {
        res: (v) => { clearTimeout(timer); resolve(v); },
        rej: (e) => { clearTimeout(timer); reject(e); }
      });
      this._getSDFWorker().postMessage({ id, primitives, min, max, res: 30, smoothPasses });
    });

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(out.positions, 3));
    geo.setIndex(new THREE.BufferAttribute(out.indices, 1));
    geo.computeVertexNormals();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 2: Rotation-Minimizing Frame (Bishop Frame) Generalized Cylinder
  // ---------------------------------------------------------------------------
  _reconstructRMFLoft(comp, plan = {}) {
    const rawPts = comp.spinePoints.map(p => new THREE.Vector3(p.x, p.y, p.z));
    const curve = new THREE.CatmullRomCurve3(rawPts, false, 'centripetal', 0.5);

    const ringSteps = Math.max(16, Math.min(32, rawPts.length * 4));
    const radialSegs = 16;
    const superExp = THREE.MathUtils.clamp(Number(plan.superellipseExp ?? comp.superellipseExp) || 2.0, 1.4, 7.5);
    const aspect = THREE.MathUtils.clamp(Number(plan.crossSectionAspect) || 1.0, 0.45, 2.2);

    const points = [];
    const tangents = [];
    const radii = [];

    for (let i = 0; i <= ringSteps; i++) {
      const u = i / ringSteps;
      points.push(curve.getPoint(u));
      tangents.push(curve.getTangent(u).normalize());

      const rIdx = u * (comp.profileRadii.length - 1);
      const r0 = Math.floor(rIdx);
      const r1 = Math.min(comp.profileRadii.length - 1, r0 + 1);
      let r = THREE.MathUtils.lerp(comp.profileRadii[r0], comp.profileRadii[r1], rIdx - r0);
      if (i === 0 || i === ringSteps) r *= 0.35;
      radii.push(Math.max(0.005, r));
    }

    const normals = [];
    const binormals = [];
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

    const verts = [];
    const tris = [];
    const powerSigned = (v, p) => Math.sign(v) * Math.pow(Math.abs(v), p);
    const expPow = 2 / superExp;

    for (let i = 0; i <= ringSteps; i++) {
      const c = points[i], n = normals[i], b = binormals[i];
      const rx = radii[i], ry = radii[i] / aspect;

      for (let j = 0; j < radialSegs; j++) {
        const theta = (j / radialSegs) * Math.PI * 2;
        const cx = powerSigned(Math.cos(theta), expPow) * rx;
        const cy = powerSigned(Math.sin(theta), expPow) * ry;
        verts.push(
          c.x + n.x * cx + b.x * cy,
          c.y + n.y * cx + b.y * cy,
          c.z + n.z * cx + b.z * cy
        );
      }
    }

    for (let i = 0; i < ringSteps; i++) {
      const rowA = i * radialSegs, rowB = (i + 1) * radialSegs;
      for (let j = 0; j < radialSegs; j++) {
        const jNext = (j + 1) % radialSegs;
        const a = rowA + j, b = rowA + jNext, c = rowB + jNext, d = rowB + j;
        tris.push(a, b, c, a, c, d);
      }
    }

    const startCenterIdx = verts.length / 3;
    const pStart = points[0].clone().addScaledVector(tangents[0], -radii[0] * 0.4);
    verts.push(pStart.x, pStart.y, pStart.z);
    for (let j = 0; j < radialSegs; j++) tris.push(startCenterIdx, (j + 1) % radialSegs, j);

    const endCenterIdx = verts.length / 3;
    const pEnd = points[ringSteps].clone().addScaledVector(tangents[ringSteps], radii[ringSteps] * 0.4);
    verts.push(pEnd.x, pEnd.y, pEnd.z);
    const lastRow = ringSteps * radialSegs;
    for (let j = 0; j < radialSegs; j++) tris.push(endCenterIdx, lastRow + j, lastRow + ((j + 1) % radialSegs));

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setIndex(tris);
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 3: Profile Lathe & Hollow Shell Revolution
  // ---------------------------------------------------------------------------
  _reconstructLathe(comp, plan = {}, hollowShell = false) {
    const center = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
    const s = comp.bounds.size;

    let axis = new THREE.Vector3(0, 1, 0);
    let height = s.y;
    let baseRadius = Math.max(s.x, s.z) * 0.5;
    if (comp.role === 'wheel') {
      if (s.x <= s.y && s.x <= s.z) {
        axis = new THREE.Vector3(1, 0, 0); height = s.x; baseRadius = Math.max(s.y, s.z) * 0.5;
      } else {
        axis = new THREE.Vector3(0, 0, 1); height = s.z; baseRadius = Math.max(s.x, s.y) * 0.5;
      }
    }

    const ref = Math.abs(axis.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const uAxis = new THREE.Vector3().crossVectors(axis, ref).normalize();
    const vAxis = new THREE.Vector3().crossVectors(axis, uAxis).normalize();

    const profileSteps = 16;
    const radialSegs = 24;
    let radiiNorm = Array.isArray(plan.latheProfile) && plan.latheProfile.length >= 3
      ? plan.latheProfile.map(v => THREE.MathUtils.clamp(Number(v) || 0.5, 0.04, 1.35))
      : null;

    if (!radiiNorm && comp.strokePoints?.length) {
      const pts = comp.strokePoints.flat();
      const buckets = Array.from({ length: profileSteps + 1 }, () => []);
      for (const p of pts) {
        const delta = new THREE.Vector3(p.x - center.x, p.y - center.y, p.z - center.z);
        const hProj = delta.dot(axis);
        const t = THREE.MathUtils.clamp((hProj / Math.max(0.04, height)) + 0.5, 0, 1);
        const rVec = delta.clone().addScaledVector(axis, -hProj);
        buckets[Math.round(t * profileSteps)].push(rVec.length());
      }
      radiiNorm = buckets.map((arr, idx) => {
        if (arr.length > 0) {
          const avg = arr.reduce((a, b) => a + b, 0) / arr.length;
          return THREE.MathUtils.clamp(avg / Math.max(0.02, baseRadius), 0.12, 1.25);
        }
        const t = idx / profileSteps;
        return comp.role === 'wheel' ? 1.0 : (0.55 + 0.4 * Math.sin(t * Math.PI));
      });
    }

    if (!radiiNorm) {
      radiiNorm = Array.from({ length: profileSteps + 1 }, (_, i) => {
        const t = i / profileSteps;
        return comp.role === 'wheel' ? 1.0 : (0.45 + 0.45 * Math.sin(t * Math.PI));
      });
    }

    const halfH = Math.max(0.02, height * 0.5);
    const pts2D = [];

    for (let i = 0; i <= profileSteps; i++) {
      const t = i / profileSteps;
      const axial = (t - 0.5) * 2 * halfH;
      const srcIdx = t * (radiiNorm.length - 1);
      const i0 = Math.floor(srcIdx), i1 = Math.min(radiiNorm.length - 1, i0 + 1);
      const r = baseRadius * THREE.MathUtils.lerp(radiiNorm[i0], radiiNorm[i1], srcIdx - i0);
      pts2D.push(new THREE.Vector2(Math.max(0.004, r), axial));
    }

    if (hollowShell) {
      const wall = Math.max(0.008, baseRadius * 0.12);
      for (let i = profileSteps; i >= 0; i--) {
        const p = pts2D[i];
        pts2D.push(new THREE.Vector2(Math.max(0.002, p.x - wall), i === 0 ? p.y + wall : p.y));
      }
      pts2D.unshift(new THREE.Vector2(0.001, -halfH));
      pts2D.push(new THREE.Vector2(0.001, -halfH + wall));
    } else {
      pts2D.unshift(new THREE.Vector2(0.001, -halfH));
      pts2D.push(new THREE.Vector2(0.001, halfH));
    }

    const geo = new THREE.LatheGeometry(pts2D, radialSegs);
    const basis = new THREE.Matrix4().makeBasis(uAxis, axis, vAxis);
    geo.applyMatrix4(basis);
    geo.translate(center.x, center.y, center.z);
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 4: Planar Contour Projection + Ear-Clipping Bevel Extrusion
  // ---------------------------------------------------------------------------
  _reconstructBevelExtrude(comp, plan = {}, warnings = []) {
    const center = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
    const s = comp.bounds.size;

    let normal = new THREE.Vector3(0, 0, 1);
    let depth = s.z;
    if (s.y <= s.x && s.y <= s.z) {
      normal = new THREE.Vector3(0, 1, 0); depth = s.y;
    } else if (s.x <= s.y && s.x <= s.z) {
      normal = new THREE.Vector3(1, 0, 0); depth = s.x;
    }

    const ref = Math.abs(normal.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const uAxis = new THREE.Vector3().crossVectors(ref, normal).normalize();
    const vAxis = new THREE.Vector3().crossVectors(normal, uAxis).normalize();

    let contour2D = [];
    if (comp.strokePoints?.length) {
      const longest = comp.strokePoints.slice().sort((a, b) => b.length - a.length)[0];
      if (longest && longest.length >= 3) {
        for (let i = 0; i < longest.length; i++) {
          const d = new THREE.Vector3(longest[i].x - center.x, longest[i].y - center.y, longest[i].z - center.z);
          const u = d.dot(uAxis), v = d.dot(vAxis);
          if (contour2D.length === 0 || Math.hypot(u - contour2D[contour2D.length - 1].x, v - contour2D[contour2D.length - 1].y) > 0.012) {
            contour2D.push(new THREE.Vector2(u, v));
          }
        }
      }
    }

    if (contour2D.length >= 4 && this._hasSelfIntersection2D(contour2D)) {
      warnings.push(`Replaced self-intersecting 2D contour on "${comp.name}" with convex radial contour.`);
      contour2D = this._convexHull2D(contour2D);
    }

    if (contour2D.length < 4 || Math.abs(this._signedArea2D(contour2D)) < 2e-4) {
      const rx = Math.max(0.025, (Math.abs(uAxis.x) * s.x + Math.abs(uAxis.y) * s.y + Math.abs(uAxis.z) * s.z) * 0.48);
      const ry = Math.max(0.025, (Math.abs(vAxis.x) * s.x + Math.abs(vAxis.y) * s.y + Math.abs(vAxis.z) * s.z) * 0.48);
      contour2D = [];
      for (let i = 0; i < 16; i++) {
        const th = (i / 16) * Math.PI * 2;
        contour2D.push(new THREE.Vector2(Math.cos(th) * rx, Math.sin(th) * ry));
      }
    }

    if (this._signedArea2D(contour2D) < 0) contour2D.reverse();

    const shape = new THREE.Shape(contour2D);
    const bevelRatio = THREE.MathUtils.clamp(Number(plan.bevelRatio) || 0.14, 0.02, 0.35);
    const bevelSize = Math.min(depth * 0.35, Math.max(s.x, s.y, s.z) * bevelRatio * 0.25);
    const extrudeDepth = Math.max(0.018, depth - bevelSize * 2);

    const extrudeGeo = new THREE.ExtrudeGeometry(shape, {
      depth: extrudeDepth,
      bevelEnabled: true,
      bevelThickness: bevelSize,
      bevelSize,
      bevelSegments: 2,
      curveSegments: 10
    });
    extrudeGeo.center();

    const basis = new THREE.Matrix4().makeBasis(uAxis, vAxis, normal);
    extrudeGeo.applyMatrix4(basis);
    extrudeGeo.translate(center.x, center.y, center.z);
    return extrudeGeo;
  }

  _signedArea2D(pts) {
    let area = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i], b = pts[(i + 1) % pts.length];
      area += a.x * b.y - b.x * a.y;
    }
    return area * 0.5;
  }

  _hasSelfIntersection2D(pts) {
    const n = pts.length;
    if (n < 4) return false;
    const segsIntersect = (a, b, c, d) => {
      const ccw = (p1, p2, p3) => (p3.y - p1.y) * (p2.x - p1.x) > (p2.y - p1.y) * (p3.x - p1.x);
      return ccw(a, c, d) !== ccw(b, c, d) && ccw(a, b, c) !== ccw(a, b, d);
    };
    for (let i = 0; i < n; i++) {
      const a = pts[i], b = pts[(i + 1) % n];
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        const c = pts[j], d = pts[(j + 1) % n];
        if (segsIntersect(a, b, c, d)) return true;
      }
    }
    return false;
  }

  _convexHull2D(pts) {
    const sorted = pts.slice().sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lower = [];
    for (const p of sorted) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    const upper = [];
    for (let i = sorted.length - 1; i >= 0; i--) {
      const p = sorted[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    lower.pop();
    upper.pop();
    return lower.concat(upper);
  }

  // ---------------------------------------------------------------------------
  // Topological Repair: Vertex Welding, Degenerate Prune, Winding, Taubin Smooth
  // ---------------------------------------------------------------------------
  _cleanAndRepairGeometry(geometry, { smoothPasses = 2, forceOutward = true } = {}) {
    const posAttr = geometry.getAttribute('position');
    if (!posAttr || posAttr.count === 0) return geometry;

    const rawIndex = geometry.getIndex();
    const rawIndices = rawIndex
      ? Array.from(rawIndex.array)
      : Array.from({ length: posAttr.count }, (_, i) => i);

    const tol = 1e-5;
    const invTol = 1 / tol;
    const vertMap = new Map();
    const weldedVerts = [];
    const remap = new Int32Array(posAttr.count);

    for (let i = 0; i < posAttr.count; i++) {
      const x = posAttr.getX(i), y = posAttr.getY(i), z = posAttr.getZ(i);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        remap[i] = 0;
        continue;
      }
      const key = `${Math.round(x * invTol)}_${Math.round(y * invTol)}_${Math.round(z * invTol)}`;
      let newIdx = vertMap.get(key);
      if (newIdx === undefined) {
        newIdx = weldedVerts.length / 3;
        weldedVerts.push(x, y, z);
        vertMap.set(key, newIdx);
      }
      remap[i] = newIdx;
    }

    const cleanIndices = [];
    for (let t = 0; t + 2 < rawIndices.length; t += 3) {
      const a = remap[rawIndices[t]], b = remap[rawIndices[t + 1]], c = remap[rawIndices[t + 2]];
      if (a === b || b === c || a === c) continue;

      const ax = weldedVerts[a * 3], ay = weldedVerts[a * 3 + 1], az = weldedVerts[a * 3 + 2];
      const bx = weldedVerts[b * 3], by = weldedVerts[b * 3 + 1], bz = weldedVerts[b * 3 + 2];
      const cx = weldedVerts[c * 3], cy = weldedVerts[c * 3 + 1], cz = weldedVerts[c * 3 + 2];
      const ex1 = bx - ax, ey1 = by - ay, ez1 = bz - az;
      const ex2 = cx - ax, ey2 = cy - ay, ez2 = cz - az;
      const area2 = Math.hypot(ey1 * ez2 - ez1 * ey2, ez1 * ex2 - ex1 * ez2, ex1 * ey2 - ey1 * ex2);
      if (area2 < 1e-10) continue;

      cleanIndices.push(a, b, c);
    }

    if (forceOutward && cleanIndices.length >= 12) {
      let signedVol6 = 0;
      for (let t = 0; t < cleanIndices.length; t += 3) {
        const a = cleanIndices[t] * 3, b = cleanIndices[t + 1] * 3, c = cleanIndices[t + 2] * 3;
        const v0x = weldedVerts[a], v0y = weldedVerts[a + 1], v0z = weldedVerts[a + 2];
        const v1x = weldedVerts[b], v1y = weldedVerts[b + 1], v1z = weldedVerts[b + 2];
        const v2x = weldedVerts[c], v2y = weldedVerts[c + 1], v2z = weldedVerts[c + 2];
        signedVol6 +=
          v0x * (v1y * v2z - v1z * v2y) +
          v0y * (v1z * v2x - v1x * v2z) +
          v0z * (v1x * v2y - v1y * v2x);
      }
      if (signedVol6 < 0) {
        for (let t = 0; t < cleanIndices.length; t += 3) {
          const tmp = cleanIndices[t + 1];
          cleanIndices[t + 1] = cleanIndices[t + 2];
          cleanIndices[t + 2] = tmp;
        }
      }
    }

    const vCount = weldedVerts.length / 3;
    if (smoothPasses > 0 && vCount > 4 && cleanIndices.length >= 12) {
      const neighbors = Array.from({ length: vCount }, () => new Set());
      for (let t = 0; t < cleanIndices.length; t += 3) {
        const a = cleanIndices[t], b = cleanIndices[t + 1], c = cleanIndices[t + 2];
        neighbors[a].add(b); neighbors[a].add(c);
        neighbors[b].add(a); neighbors[b].add(c);
        neighbors[c].add(a); neighbors[c].add(b);
      }

      const scratch = new Float32Array(weldedVerts.length);
      const laplacianStep = (src, dst, factor) => {
        for (let i = 0; i < vCount; i++) {
          const nbrs = neighbors[i];
          const i3 = i * 3;
          if (nbrs.size === 0) {
            dst[i3] = src[i3]; dst[i3 + 1] = src[i3 + 1]; dst[i3 + 2] = src[i3 + 2];
            continue;
          }
          let sx = 0, sy = 0, sz = 0;
          for (const n of nbrs) {
            const n3 = n * 3;
            sx += src[n3]; sy += src[n3 + 1]; sz += src[n3 + 2];
          }
          const inv = 1 / nbrs.size;
          dst[i3] = src[i3] + factor * (sx * inv - src[i3]);
          dst[i3 + 1] = src[i3 + 1] + factor * (sy * inv - src[i3 + 1]);
          dst[i3 + 2] = src[i3 + 2] + factor * (sz * inv - src[i3 + 2]);
        }
      };

      const cur = new Float32Array(weldedVerts);
      for (let p = 0; p < smoothPasses; p++) {
        laplacianStep(cur, scratch, 0.45);
        laplacianStep(scratch, cur, -0.48);
      }
      for (let i = 0; i < cur.length; i++) weldedVerts[i] = cur[i];
    }

    const outGeo = new THREE.BufferGeometry();
    outGeo.setAttribute('position', new THREE.Float32BufferAttribute(weldedVerts, 3));
    outGeo.setIndex(cleanIndices);
    outGeo.computeVertexNormals();
    outGeo.computeBoundingBox();
    outGeo.computeBoundingSphere();
    geometry.dispose();
    return outGeo;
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

    let boundaryEdges = 0;
    let nonManifoldEdges = 0;
    for (const count of edgeCounts.values()) {
      if (count === 1) boundaryEdges++;
      else if (count > 2) nonManifoldEdges++;
    }

    return {
      manifold: boundaryEdges === 0 && nonManifoldEdges === 0,
      boundaryEdges,
      nonManifoldEdges,
      totalEdges: edgeCounts.size
    };
  }

  _packageMeshPart({ id, name, role, generatorUsed, geometry, componentRef, mergedComponents, warnings }) {
    const pos = geometry.getAttribute('position');
    const idx = geometry.getIndex();
    if (!pos || pos.count < 3 || !idx || idx.count < 3) {
      warnings.push(`Part "${name}" generated empty geometry and was skipped.`);
      return null;
    }

    const manifoldReport = this._auditManifold(geometry);
    if (manifoldReport.nonManifoldEdges > 0) {
      warnings.push(`Part "${name}" has ${manifoldReport.nonManifoldEdges} non-manifold edge(s).`);
    }

    const mat = new THREE.MeshStandardMaterial({
      color: new THREE.Color(componentRef.color || '#cbd5e1'),
      roughness: 0.62,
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
      mergedComponents,
      vertexCount: pos.count,
      triangleCount: Math.floor(idx.count / 3),
      manifoldReport
    };
  }
}
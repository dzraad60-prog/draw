import * as THREE from 'three';

/**
 * ReconstructionEngine (Stage 2 — Reconstruction)
 * -----------------------------------------------
 * Converts Stage 1 volumetric blueprints + raw 3D strokes into clean,
 * watertight, manifold 3D triangle meshes (no fake primitive placeholders).
 */
export class ReconstructionEngine {
  constructor() {
    this.stage = 2;
    this.stageName = 'Reconstruction';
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
                  enum: ['sdf_marching_cubes', 'rmf_loft', 'lathe_revolve', 'bevel_extrude']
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
                  description: 'Normalized radial multipliers [0.05..1.2] from bottom to top for lathe_revolve.'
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
      const { blueprint, strokes = [], aiClient = null, mode = 'gemini4-live' } = input || {};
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
        const planRes = await this._queryGeminiReconstructionPlan(aiClient, blueprint);
        const plans = planRes?.args?.partPlans || [];
        for (const p of plans) {
          if (p.componentId) aiPlanMap.set(p.componentId, p);
        }
      }

      onProgress(0.25, 'Stage 2/5 — Bridging structural connections...');
      this._snapConnectedEndpoints(blueprint);

      const rootGroup = new THREE.Group();
      rootGroup.name = blueprint.label || 'ReconstructedObject';

      const parts = [];
      // Group components by blendGroup for fused SDF Marching Tetrahedra reconstruction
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

      // 1. Fused SDF Blend Groups (organic bodies, overlapping parts)
      for (const [groupName, groupComps] of sdfGroups.entries()) {
        onProgress(
          0.3 + (completedJobs / Math.max(1, totalJobs)) * 0.55,
          `Stage 2/5 — Extracting fused SDF manifold "${groupName}"...`
        );

        let geo = this._reconstructSDFGroup(groupComps, warnings);
        const smoothPasses = Math.max(
          2,
          Math.min(8, Math.round(groupComps[0]._plan.smoothingPasses ?? 4))
        );
        geo = this._cleanAndRepairGeometry(geo, { smoothPasses, forceOutward: true });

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
      }

      // 2. Individual Structural Components (RMF Loft, Lathe, Bevel Extrude, or Standalone SDF)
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
        } else if (gen === 'lathe_revolve') {
          geo = this._reconstructLathe(comp, comp._plan);
          defaultSmooth = 1;
        } else if (gen === 'bevel_extrude') {
          geo = this._reconstructBevelExtrude(comp, comp._plan, warnings);
          defaultSmooth = 0;
        } else {
          geo = this._reconstructSDFGroup([comp], warnings);
          defaultSmooth = 3;
        }

        const passes = Math.max(0, Math.min(8, Math.round(comp._plan.smoothingPasses ?? defaultSmooth)));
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
      '- rmf_loft: limbs, tails, horns, necks, pipes, curved arms/tentacles.',
      '- lathe_revolve: radially symmetric parts (vessels, wheels, lamps, cups, domes).',
      '- bevel_extrude: planar mechanical plates, wings, blades, furniture panels.',
      'Call submit_reconstruction_plan now.'
    ].join('\n');

    return aiClient.invokeStageTool('submit_reconstruction_plan', prompt, [], 35000);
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

      // Pull the closer endpoint gently toward parent center/anchor if detached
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
  // GENERATOR 1: Implicit SDF + Marching Tetrahedra (Guaranteed Watertight)
  // ---------------------------------------------------------------------------
  _reconstructSDFGroup(components, warnings) {
    // Build list of implicit primitives from component spines + ellipsoid cores
    const primitives = [];
    const min = new THREE.Vector3(Infinity, Infinity, Infinity);
    const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);

    let maxR = 0.02;

    for (const comp of components) {
      const smoothK = THREE.MathUtils.clamp(Number(comp._plan?.blendSmoothness) || 0.035, 0.008, 0.11);
      const spine = comp.spinePoints || [];
      const radii = comp.profileRadii || [];
      const aspect = THREE.MathUtils.clamp(Number(comp._plan?.crossSectionAspect) || 1.0, 0.45, 2.2);

      // Add capsule segments along spine
      for (let i = 0; i < spine.length - 1; i++) {
        const a = new THREE.Vector3(spine[i].x, spine[i].y, spine[i].z);
        const b = new THREE.Vector3(spine[i + 1].x, spine[i + 1].y, spine[i + 1].z);
        const rA = Math.max(0.01, radii[i] || 0.03);
        const rB = Math.max(0.01, radii[i + 1] || rA);
        maxR = Math.max(maxR, rA, rB);

        const pad = Math.max(rA, rB) + smoothK * 2.0 + 0.03;
        min.x = Math.min(min.x, a.x - pad, b.x - pad);
        min.y = Math.min(min.y, a.y - pad, b.y - pad);
        min.z = Math.min(min.z, a.z - pad, b.z - pad);
        max.x = Math.max(max.x, a.x + pad, b.x + pad);
        max.y = Math.max(max.y, a.y + pad, b.y + pad);
        max.z = Math.max(max.z, a.z + pad, b.z + pad);

        primitives.push({
          type: 'tapered_capsule',
          ax: a.x, ay: a.y, az: a.z,
          bx: b.x, by: b.y, bz: b.z,
          rA, rB,
          smoothK,
          aspect
        });
      }

      // Add core/head ellipsoid mass so bulky bodies fill out naturally
      if (comp.role === 'core' || comp.role === 'head' || comp.role === 'shell') {
        const c = comp.bounds.center;
        const s = comp.bounds.size;
        const rx = Math.max(0.02, s.x * 0.44);
        const ry = Math.max(0.02, s.y * 0.44);
        const rz = Math.max(0.02, s.z * 0.44);
        const pad = Math.max(rx, ry, rz) + smoothK * 2.0 + 0.03;

        min.x = Math.min(min.x, c.x - pad);
        min.y = Math.min(min.y, c.y - pad);
        min.z = Math.min(min.z, c.z - pad);
        max.x = Math.max(max.x, c.x + pad);
        max.y = Math.max(max.y, c.y + pad);
        max.z = Math.max(max.z, c.z + pad);

        primitives.push({
          type: 'ellipsoid',
          cx: c.x, cy: c.y, cz: c.z,
          rx, ry, rz,
          smoothK
        });
      }
    }

    if (primitives.length === 0) {
      warnings.push('SDF group had no primitives; returning empty geometry.');
      return new THREE.BufferGeometry();
    }

    const size = new THREE.Vector3().subVectors(max, min);
    const maxDim = Math.max(0.1, size.x, size.y, size.z);
    // Adaptive grid resolution balanced for Quest performance + smooth silhouettes
    const baseRes = 34;
    const nx = Math.max(14, Math.min(44, Math.ceil((size.x / maxDim) * baseRes)));
    const ny = Math.max(14, Math.min(44, Math.ceil((size.y / maxDim) * baseRes)));
    const nz = Math.max(14, Math.min(44, Math.ceil((size.z / maxDim) * baseRes)));

    const dx = size.x / nx;
    const dy = size.y / ny;
    const dz = size.z / nz;

    const evalSDF = (px, py, pz) => {
      let d = Infinity;
      for (let p = 0; p < primitives.length; p++) {
        const pr = primitives[p];
        let dp;
        if (pr.type === 'tapered_capsule') {
          const abx = pr.bx - pr.ax;
          const aby = pr.by - pr.ay;
          const abz = pr.bz - pr.az;
          const apx = px - pr.ax;
          const apy = py - pr.ay;
          const apz = pz - pr.az;
          const abLen2 = abx * abx + aby * aby + abz * abz;
          const h = abLen2 > 1e-9
            ? Math.max(0, Math.min(1, (apx * abx + apy * aby + apz * abz) / abLen2))
            : 0;
          const qx = apx - abx * h;
          const qy = apy - aby * h;
          const qz = apz - abz * h;
          const dist = Math.sqrt(qx * qx + qy * qy + (qz / pr.aspect) * (qz / pr.aspect));
          dp = dist - (pr.rA + (pr.rB - pr.rA) * h);
        } else {
          const qx = (px - pr.cx) / pr.rx;
          const qy = (py - pr.cy) / pr.ry;
          const qz = (pz - pr.cz) / pr.rz;
          const k0 = Math.sqrt(qx * qx + qy * qy + qz * qz);
          if (k0 < 1e-6) {
            dp = -Math.min(pr.rx, pr.ry, pr.rz);
          } else {
            const q2x = qx / pr.rx;
            const q2y = qy / pr.ry;
            const q2z = qz / pr.rz;
            const k1 = Math.sqrt(q2x * q2x + q2y * q2y + q2z * q2z);
            dp = k0 * (k0 - 1.0) / Math.max(1e-6, k1);
          }
        }

        if (d === Infinity) {
          d = dp;
        } else {
          // Polynomial smooth-min (smin) for organic fusion
          const k = pr.smoothK;
          const h = Math.max(k - Math.abs(d - dp), 0.0) / k;
          d = Math.min(d, dp) - h * h * k * 0.25;
        }
      }
      return d;
    };

    // Sample scalar SDF on 3D lattice
    const sx = nx + 1;
    const sy = ny + 1;
    const sz = nz + 1;
    const field = new Float32Array(sx * sy * sz);
    const idx3 = (i, j, k) => (k * sy + j) * sx + i;

    for (let k = 0; k < sz; k++) {
      const pz = min.z + k * dz;
      for (let j = 0; j < sy; j++) {
        const py = min.y + j * dy;
        for (let i = 0; i < sx; i++) {
          const px = min.x + i * dx;
          field[idx3(i, j, k)] = evalSDF(px, py, pz);
        }
      }
    }

    // Marching Tetrahedra: split each cube into 6 tetrahedra (guaranteed watertight!)
    const tetraIndices = [
      [0, 5, 1, 6],
      [0, 1, 2, 6],
      [0, 2, 3, 6],
      [0, 3, 7, 6],
      [0, 7, 4, 6],
      [0, 4, 5, 6]
    ];

    const cornerOffsets = [
      [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
      [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]
    ];

    const edgeVertCache = new Map();
    const vertices = [];
    const indices = [];

    const getEdgeVert = (gA, gB, pA, pB, vA, vB) => {
      const key = gA < gB ? `${gA}_${gB}` : `${gB}_${gA}`;
      const cached = edgeVertCache.get(key);
      if (cached !== undefined) return cached;

      const denom = vB - vA;
      const t = Math.abs(denom) > 1e-9 ? THREE.MathUtils.clamp(-vA / denom, 0, 1) : 0.5;
      const vx = pA[0] + (pB[0] - pA[0]) * t;
      const vy = pA[1] + (pB[1] - pA[1]) * t;
      const vz = pA[2] + (pB[2] - pA[2]) * t;

      const vIdx = vertices.length / 3;
      vertices.push(vx, vy, vz);
      edgeVertCache.set(key, vIdx);
      return vIdx;
    };

    const emitTri = (a, b, c) => {
      // Orient triangle normal along outward SDF gradient
      const ax = vertices[a * 3], ay = vertices[a * 3 + 1], az = vertices[a * 3 + 2];
      const bx = vertices[b * 3], by = vertices[b * 3 + 1], bz = vertices[b * 3 + 2];
      const cx = vertices[c * 3], cy = vertices[c * 3 + 1], cz = vertices[c * 3 + 2];

      const e1x = bx - ax, e1y = by - ay, e1z = bz - az;
      const e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
      const nxTri = e1y * e2z - e1z * e2y;
      const nyTri = e1z * e2x - e1x * e2z;
      const nzTri = e1x * e2y - e1y * e2x;

      const mx = (ax + bx + cx) / 3;
      const my = (ay + by + cy) / 3;
      const mz = (az + bz + cz) / 3;
      const eps = Math.min(dx, dy, dz) * 0.35;
      const gx = evalSDF(mx + eps, my, mz) - evalSDF(mx - eps, my, mz);
      const gy = evalSDF(mx, my + eps, mz) - evalSDF(mx, my - eps, mz);
      const gz = evalSDF(mx, my, mz + eps) - evalSDF(mx, my, mz - eps);

      if (nxTri * gx + nyTri * gy + nzTri * gz >= 0) {
        indices.push(a, b, c);
      } else {
        indices.push(a, c, b);
      }
    };

    const cPos = new Array(8);
    const cVal = new Float32Array(8);
    const cGid = new Int32Array(8);

    for (let k = 0; k < nz; k++) {
      for (let j = 0; j < ny; j++) {
        for (let i = 0; i < nx; i++) {
          let allNeg = true;
          let allPos = true;
          for (let c = 0; c < 8; c++) {
            const ci = i + cornerOffsets[c][0];
            const cj = j + cornerOffsets[c][1];
            const ck = k + cornerOffsets[c][2];
            const gid = idx3(ci, cj, ck);
            const val = field[gid];
            cGid[c] = gid;
            cVal[c] = val;
            cPos[c] = [min.x + ci * dx, min.y + cj * dy, min.z + ck * dz];
            if (val >= 0) allNeg = false;
            if (val < 0) allPos = false;
          }
          if (allNeg || allPos) continue;

          for (let t = 0; t < 6; t++) {
            const tet = tetraIndices[t];
            const inside = [];
            const outside = [];
            for (let m = 0; m < 4; m++) {
              const id = tet[m];
              if (cVal[id] < 0) inside.push(id);
              else outside.push(id);
            }

            if (inside.length === 0 || inside.length === 4) continue;

            if (inside.length === 1) {
              const a = inside[0];
              const [b, c, d] = outside;
              const v1 = getEdgeVert(cGid[a], cGid[b], cPos[a], cPos[b], cVal[a], cVal[b]);
              const v2 = getEdgeVert(cGid[a], cGid[c], cPos[a], cPos[c], cVal[a], cVal[c]);
              const v3 = getEdgeVert(cGid[a], cGid[d], cPos[a], cPos[d], cVal[a], cVal[d]);
              emitTri(v1, v2, v3);
            } else if (inside.length === 3) {
              const a = outside[0];
              const [b, c, d] = inside;
              const v1 = getEdgeVert(cGid[a], cGid[b], cPos[a], cPos[b], cVal[a], cVal[b]);
              const v2 = getEdgeVert(cGid[a], cGid[c], cPos[a], cPos[c], cVal[a], cVal[c]);
              const v3 = getEdgeVert(cGid[a], cGid[d], cPos[a], cPos[d], cVal[a], cVal[d]);
              emitTri(v1, v3, v2);
            } else if (inside.length === 2) {
              const [a, b] = inside;
              const [c, d] = outside;
              const vAC = getEdgeVert(cGid[a], cGid[c], cPos[a], cPos[c], cVal[a], cVal[c]);
              const vAD = getEdgeVert(cGid[a], cGid[d], cPos[a], cPos[d], cVal[a], cVal[d]);
              const vBC = getEdgeVert(cGid[b], cGid[c], cPos[b], cPos[c], cVal[b], cVal[c]);
              const vBD = getEdgeVert(cGid[b], cGid[d], cPos[b], cPos[d], cVal[b], cVal[d]);
              emitTri(vAC, vAD, vBC);
              emitTri(vAD, vBD, vBC);
            }
          }
        }
      }
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
    geo.setIndex(indices);
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 2: Rotation-Minimizing Frame (Bishop Frame) Generalized Cylinder
  // ---------------------------------------------------------------------------
  _reconstructRMFLoft(comp, plan = {}) {
    const rawPts = comp.spinePoints.map(p => new THREE.Vector3(p.x, p.y, p.z));
    const curve = new THREE.CatmullRomCurve3(rawPts, false, 'centripetal', 0.5);

    const ringSteps = Math.max(16, Math.min(36, rawPts.length * 4));
    const radialSegs = 18;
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
      const frac = rIdx - r0;
      let r = THREE.MathUtils.lerp(comp.profileRadii[r0], comp.profileRadii[r1], frac);
      // Smooth dome taper at very start and end caps
      if (i === 0 || i === ringSteps) r *= 0.35;
      radii.push(Math.max(0.004, r));
    }

    // Compute Double-Reflection Rotation-Minimizing Frames (Wang et al.)
    const normals = [];
    const binormals = [];

    const t0 = tangents[0];
    const refUp = Math.abs(t0.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    let n0 = new THREE.Vector3().crossVectors(t0, refUp).normalize();
    let b0 = new THREE.Vector3().crossVectors(t0, n0).normalize();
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
    const ringStride = radialSegs;

    const powerSigned = (v, p) => Math.sign(v) * Math.pow(Math.abs(v), p);
    const expPow = 2 / superExp;

    for (let i = 0; i <= ringSteps; i++) {
      const c = points[i];
      const n = normals[i];
      const b = binormals[i];
      const rx = radii[i];
      const ry = radii[i] / aspect;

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
      const rowA = i * ringStride;
      const rowB = (i + 1) * ringStride;
      for (let j = 0; j < radialSegs; j++) {
        const jNext = (j + 1) % radialSegs;
        const a = rowA + j;
        const b = rowA + jNext;
        const c = rowB + jNext;
        const d = rowB + j;
        tris.push(a, b, c, a, c, d);
      }
    }

    // Pole cap vertices for watertight closure
    const startCenterIdx = verts.length / 3;
    const pStart = points[0].clone().addScaledVector(tangents[0], -radii[0] * 0.4);
    verts.push(pStart.x, pStart.y, pStart.z);
    for (let j = 0; j < radialSegs; j++) {
      const jNext = (j + 1) % radialSegs;
      tris.push(startCenterIdx, jNext, j);
    }

    const endCenterIdx = verts.length / 3;
    const pEnd = points[ringSteps].clone().addScaledVector(tangents[ringSteps], radii[ringSteps] * 0.4);
    verts.push(pEnd.x, pEnd.y, pEnd.z);
    const lastRow = ringSteps * ringStride;
    for (let j = 0; j < radialSegs; j++) {
      const jNext = (j + 1) % radialSegs;
      tris.push(endCenterIdx, lastRow + j, lastRow + jNext);
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setIndex(tris);
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 3: Profile Lathe Revolution
  // ---------------------------------------------------------------------------
  _reconstructLathe(comp, plan = {}) {
    const center = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
    const s = comp.bounds.size;

    // Determine revolution axis (vertical Y for vessels/lamps, or shortest axis for wheels)
    let axis = new THREE.Vector3(0, 1, 0);
    let height = s.y;
    let baseRadius = Math.max(s.x, s.z) * 0.5;
    if (comp.role === 'wheel') {
      if (s.x <= s.y && s.x <= s.z) {
        axis = new THREE.Vector3(1, 0, 0);
        height = s.x;
        baseRadius = Math.max(s.y, s.z) * 0.5;
      } else {
        axis = new THREE.Vector3(0, 0, 1);
        height = s.z;
        baseRadius = Math.max(s.x, s.y) * 0.5;
      }
    }

    const ref = Math.abs(axis.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const uAxis = new THREE.Vector3().crossVectors(axis, ref).normalize();
    const vAxis = new THREE.Vector3().crossVectors(axis, uAxis).normalize();

    const profileSteps = 18;
    const radialSegs = 28;
    let radiiNorm = Array.isArray(plan.latheProfile) && plan.latheProfile.length >= 3
      ? plan.latheProfile.map(v => THREE.MathUtils.clamp(Number(v) || 0.5, 0.04, 1.35))
      : null;

    // Extract radial silhouette directly from drawn strokes if available
    if (!radiiNorm && comp.strokePoints?.length) {
      const pts = comp.strokePoints.flat();
      const buckets = Array.from({ length: profileSteps + 1 }, () => []);
      for (const p of pts) {
        const delta = new THREE.Vector3(p.x - center.x, p.y - center.y, p.z - center.z);
        const hProj = delta.dot(axis);
        const t = THREE.MathUtils.clamp((hProj / Math.max(0.04, height)) + 0.5, 0, 1);
        const rVec = delta.clone().addScaledVector(axis, -hProj);
        const rDist = rVec.length();
        const bIdx = Math.round(t * profileSteps);
        buckets[bIdx].push(rDist);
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

    const verts = [];
    const tris = [];
    const halfH = Math.max(0.02, height * 0.5);

    for (let i = 0; i <= profileSteps; i++) {
      const t = i / profileSteps;
      const axial = (t - 0.5) * 2 * halfH;
      const srcIdx = t * (radiiNorm.length - 1);
      const i0 = Math.floor(srcIdx);
      const i1 = Math.min(radiiNorm.length - 1, i0 + 1);
      const r = baseRadius * THREE.MathUtils.lerp(radiiNorm[i0], radiiNorm[i1], srcIdx - i0);

      for (let j = 0; j < radialSegs; j++) {
        const theta = (j / radialSegs) * Math.PI * 2;
        const px = center.x + axis.x * axial + (uAxis.x * Math.cos(theta) + vAxis.x * Math.sin(theta)) * r;
        const py = center.y + axis.y * axial + (uAxis.y * Math.cos(theta) + vAxis.y * Math.sin(theta)) * r;
        const pz = center.z + axis.z * axial + (uAxis.z * Math.cos(theta) + vAxis.z * Math.sin(theta)) * r;
        verts.push(px, py, pz);
      }
    }

    for (let i = 0; i < profileSteps; i++) {
      const rowA = i * radialSegs;
      const rowB = (i + 1) * radialSegs;
      for (let j = 0; j < radialSegs; j++) {
        const jNext = (j + 1) % radialSegs;
        tris.push(rowA + j, rowA + jNext, rowB + jNext);
        tris.push(rowA + j, rowB + jNext, rowB + j);
      }
    }

    // Bottom & top pole caps
    const botIdx = verts.length / 3;
    verts.push(center.x - axis.x * halfH, center.y - axis.y * halfH, center.z - axis.z * halfH);
    for (let j = 0; j < radialSegs; j++) {
      tris.push(botIdx, (j + 1) % radialSegs, j);
    }

    const topIdx = verts.length / 3;
    verts.push(center.x + axis.x * halfH, center.y + axis.y * halfH, center.z + axis.z * halfH);
    const topRow = profileSteps * radialSegs;
    for (let j = 0; j < radialSegs; j++) {
      tris.push(topIdx, topRow + j, topRow + ((j + 1) % radialSegs));
    }

    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    geo.setIndex(tris);
    return geo;
  }

  // ---------------------------------------------------------------------------
  // GENERATOR 4: Planar Contour Projection + Ear-Clipping Bevel Extrusion
  // ---------------------------------------------------------------------------
  _reconstructBevelExtrude(comp, plan = {}, warnings = []) {
    const center = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
    const s = comp.bounds.size;

    // Pick extrusion normal along shortest extent axis
    let normal = new THREE.Vector3(0, 0, 1);
    let depth = s.z;
    if (s.y <= s.x && s.y <= s.z) {
      normal = new THREE.Vector3(0, 1, 0);
      depth = s.y;
    } else if (s.x <= s.y && s.x <= s.z) {
      normal = new THREE.Vector3(1, 0, 0);
      depth = s.x;
    }

    const ref = Math.abs(normal.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const uAxis = new THREE.Vector3().crossVectors(ref, normal).normalize();
    const vAxis = new THREE.Vector3().crossVectors(normal, uAxis).normalize();

    let contour2D = [];
    if (comp.strokePoints?.length) {
      // Take longest closed or open stroke projected onto (uAxis, vAxis)
      const longest = comp.strokePoints.slice().sort((a, b) => b.length - a.length)[0];
      if (longest && longest.length >= 3) {
        for (let i = 0; i < longest.length; i++) {
          const d = new THREE.Vector3(longest[i].x - center.x, longest[i].y - center.y, longest[i].z - center.z);
          const u = d.dot(uAxis);
          const v = d.dot(vAxis);
          if (contour2D.length === 0 || Math.hypot(u - contour2D[contour2D.length - 1].x, v - contour2D[contour2D.length - 1].y) > 0.012) {
            contour2D.push(new THREE.Vector2(u, v));
          }
        }
      }
    }

    // Fallback to clean chamfered superellipse contour if stroke was non-planar or sparse
    if (contour2D.length < 4 || this._hasSelfIntersection2D(contour2D)) {
      if (contour2D.length >= 4) {
        warnings.push(`Replaced self-intersecting 2D contour on "${comp.name}" with convex radial contour.`);
        contour2D = this._convexHull2D(contour2D);
      } else {
        const rx = Math.max(0.02, (Math.abs(uAxis.x) * s.x + Math.abs(uAxis.y) * s.y + Math.abs(uAxis.z) * s.z) * 0.48);
        const ry = Math.max(0.02, (Math.abs(vAxis.x) * s.x + Math.abs(vAxis.y) * s.y + Math.abs(vAxis.z) * s.z) * 0.48);
        contour2D = [];
        for (let i = 0; i < 16; i++) {
          const th = (i / 16) * Math.PI * 2;
          contour2D.push(new THREE.Vector2(Math.cos(th) * rx, Math.sin(th) * ry));
        }
      }
    }

    // Ensure CCW winding in 2D
    if (this._signedArea2D(contour2D) < 0) contour2D.reverse();

    const shape = new THREE.Shape(contour2D);
    const bevelRatio = THREE.MathUtils.clamp(Number(plan.bevelRatio) || 0.14, 0.02, 0.35);
    const bevelSize = Math.min(depth * 0.35, Math.max(s.x, s.y, s.z) * bevelRatio * 0.25);
    const extrudeDepth = Math.max(0.015, depth - bevelSize * 2);

    const extrudeGeo = new THREE.ExtrudeGeometry(shape, {
      depth: extrudeDepth,
      bevelEnabled: true,
      bevelThickness: bevelSize,
      bevelSize,
      bevelSegments: 2,
      curveSegments: 12
    });
    extrudeGeo.center();

    // Rotate from local XY+Z into (uAxis, vAxis, normal) world frame
    const basis = new THREE.Matrix4().makeBasis(uAxis, vAxis, normal);
    extrudeGeo.applyMatrix4(basis);
    extrudeGeo.translate(center.x, center.y, center.z);
    return extrudeGeo;
  }

  _signedArea2D(pts) {
    let area = 0;
    for (let i = 0; i < pts.length; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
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
      const a = pts[i];
      const b = pts[(i + 1) % n];
      for (let j = i + 2; j < n; j++) {
        if (i === 0 && j === n - 1) continue;
        const c = pts[j];
        const d = pts[(j + 1) % n];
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

    // 1. Spatial-hash vertex welding
    const tol = 1e-5;
    const invTol = 1 / tol;
    const vertMap = new Map();
    const weldedVerts = [];
    const remap = new Int32Array(posAttr.count);

    for (let i = 0; i < posAttr.count; i++) {
      const x = posAttr.getX(i);
      const y = posAttr.getY(i);
      const z = posAttr.getZ(i);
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

    // 2. Prune degenerate triangles
    const cleanIndices = [];
    for (let t = 0; t + 2 < rawIndices.length; t += 3) {
      const a = remap[rawIndices[t]];
      const b = remap[rawIndices[t + 1]];
      const c = remap[rawIndices[t + 2]];
      if (a === b || b === c || a === c) continue;

      const ax = weldedVerts[a * 3], ay = weldedVerts[a * 3 + 1], az = weldedVerts[a * 3 + 2];
      const bx = weldedVerts[b * 3], by = weldedVerts[b * 3 + 1], bz = weldedVerts[b * 3 + 2];
      const cx = weldedVerts[c * 3], cy = weldedVerts[c * 3 + 1], cz = weldedVerts[c * 3 + 2];
      const ex1 = bx - ax, ey1 = by - ay, ez1 = bz - az;
      const ex2 = cx - ax, ey2 = cy - ay, ez2 = cz - az;
      const area2 = Math.hypot(
        ey1 * ez2 - ez1 * ey2,
        ez1 * ex2 - ex1 * ez2,
        ex1 * ey2 - ey1 * ex2
      );
      if (area2 < 1e-10) continue;

      cleanIndices.push(a, b, c);
    }

    // 3. Enforce outward winding via signed mesh volume
    if (forceOutward && cleanIndices.length >= 12) {
      let signedVol6 = 0;
      for (let t = 0; t < cleanIndices.length; t += 3) {
        const a = cleanIndices[t] * 3;
        const b = cleanIndices[t + 1] * 3;
        const c = cleanIndices[t + 2] * 3;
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

    // 4. Taubin shrink-free smoothing (lambda = 0.45, mu = -0.48)
    const vCount = weldedVerts.length / 3;
    if (smoothPasses > 0 && vCount > 4 && cleanIndices.length >= 12) {
      const neighbors = Array.from({ length: vCount }, () => new Set());
      for (let t = 0; t < cleanIndices.length; t += 3) {
        const a = cleanIndices[t];
        const b = cleanIndices[t + 1];
        const c = cleanIndices[t + 2];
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
            dst[i3] = src[i3];
            dst[i3 + 1] = src[i3 + 1];
            dst[i3 + 2] = src[i3 + 2];
            continue;
          }
          let sx = 0, sy = 0, sz = 0;
          for (const n of nbrs) {
            const n3 = n * 3;
            sx += src[n3];
            sy += src[n3 + 1];
            sz += src[n3 + 2];
          }
          const inv = 1 / nbrs.size;
          const dx = sx * inv - src[i3];
          const dy = sy * inv - src[i3 + 1];
          const dz = sz * inv - src[i3 + 2];
          dst[i3] = src[i3] + factor * dx;
          dst[i3 + 1] = src[i3 + 1] + factor * dy;
          dst[i3 + 2] = src[i3 + 2] + factor * dz;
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

    // Stage 2 neutral clay-sculpt material (Stage 3 builds full UV + PBR textures)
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
import * as THREE from 'three';

/**
 * PhysicsEngine (Stage 4 — Physics & Dynamics)
 * --------------------------------------------
 * Computes exact physical properties (convex hull colliders, volumetric mass,
 * center of mass, 3x3 inertia tensor, static balance) and drives a real-time
 * rigid-body + XPBD flexible-structure simulation in browser JS.
 */
export class PhysicsEngine {
  constructor(options = {}) {
    this.stage = 4;
    this.stageName = 'Physics & Dynamics';
    this.floorY = options.floorY ?? 0;
    this.gravity = options.gravity ?? -9.81;
  }

  getToolDeclaration() {
    return {
      name: 'submit_physics_spec',
      description:
        'Specify physical material properties, densities, structural flexibility, and collision/balance behavior for the reconstructed 3D object.',
      parameters: {
        type: 'OBJECT',
        properties: {
          overallBehavior: {
            type: 'STRING',
            description: 'Brief summary of mass distribution, balance stability, and flexible parts.'
          },
          enableGravity: {
            type: 'BOOLEAN',
            description: 'True to allow the object to settle onto the studio floor under gravity.'
          },
          partPhysics: {
            type: 'ARRAY',
            items: {
              type: 'OBJECT',
              properties: {
                partId: { type: 'STRING' },
                densityKgM3: {
                  type: 'NUMBER',
                  description: 'Physical density in kg/m^3 (e.g., wood=650, flesh/organic=980, aluminum=2700, steel=7800, rubber=1150, foam=120).'
                },
                restitution: { type: 'NUMBER', description: 'Bounciness 0.0 to 0.85.' },
                friction: { type: 'NUMBER', description: 'Surface friction 0.1 to 0.98.' },
                isFlexible: {
                  type: 'BOOLEAN',
                  description: 'True for soft/deformable parts like tails, tentacles, ears, antennae, cloth, or springs.'
                },
                stiffness: {
                  type: 'NUMBER',
                  description: 'XPBD bending/stretch stiffness (0.05 = very floppy, 0.95 = stiff elastic).'
                }
              },
              required: ['partId', 'densityKgM3', 'restitution', 'friction']
            }
          }
        },
        required: ['partPhysics']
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
      const { asset, blueprint, aiClient = null, mode = 'gemini4-live' } = input || {};
      if (!asset || !Array.isArray(asset.parts) || asset.parts.length === 0) {
        errors.push('Invalid RefinedAsset supplied to PhysicsEngine.');
        return this._fail(errors, warnings);
      }

      let aiSpec = { enableGravity: true, partPhysics: [] };
      if (mode === 'gemini4-live') {
        if (!aiClient) {
          errors.push('Gemini 4 Live client missing in gemini4-live mode.');
          return this._fail(errors, warnings);
        }
        onProgress(0.15, 'Stage 4/5 — Consulting Gemini 4 Live for material physics & flexibility...');
        const res = await this._queryGeminiPhysicsSpec(aiClient, asset, blueprint);
        aiSpec = res?.args || aiSpec;
      }

      const aiPartMap = new Map();
      for (const item of aiSpec.partPhysics || []) {
        if (item.partId) aiPartMap.set(item.partId, item);
      }

      const colliders = [];
      const partMassProps = [];
      const softChains = [];

      let totalMass = 0;
      const weightedCOM = new THREE.Vector3(0, 0, 0);

      for (let i = 0; i < asset.parts.length; i++) {
        const part = asset.parts[i];
        onProgress(0.25 + (i / asset.parts.length) * 0.45, `Stage 4/5 — Building convex collider & inertia for "${part.name}"...`);

        const pSpec = this._resolvePartPhysics(part, blueprint, aiPartMap.get(part.id));

        // 1. Build real 3D Convex Hull collision geometry
        const hull = this._buildConvexHull(part.geometry, warnings, part.name);
        colliders.push({
          partId: part.id,
          name: part.name,
          hullVertices: hull.vertices,
          hullTriangles: hull.triangles,
          restitution: pSpec.restitution,
          friction: pSpec.friction
        });

        // 2. Compute exact volumetric Mass, COM, and Inertia Tensor (at part local origin)
        const massProps = this._computeTetrahedralMassProperties(
          part.geometry,
          hull,
          pSpec.densityKgM3,
          warnings,
          part.name
        );
        partMassProps.push({ partId: part.id, ...massProps, spec: pSpec });

        totalMass += massProps.mass;
        weightedCOM.addScaledVector(massProps.com, massProps.mass);

        // 3. Configure XPBD soft-body chain for flexible parts
        if (pSpec.isFlexible) {
          const chain = this._createXPBDSoftChain(part, pSpec.stiffness);
          if (chain) softChains.push(chain);
        }
      }

      if (!(totalMass > 0) || !Number.isFinite(totalMass)) {
        errors.push('Computed total physical mass is non-positive or invalid.');
        return this._fail(errors, warnings);
      }

      const comLocal = weightedCOM.divideScalar(totalMass);

      onProgress(0.78, 'Stage 4/5 — Computing composite 3x3 inertia tensor & static balance...');
      const inertiaTensor = this._combineInertiaTensor(partMassProps, comLocal);

      // Static balance evaluation (is COM XZ projection inside lowest-contact support hull?)
      const balanceCheck = this._evaluateStaticBalance(colliders, comLocal);
      if (!balanceCheck.balanced) {
        warnings.push(
          `Center of mass projects ${balanceCheck.overhangMeters.toFixed(3)}m outside base support polygon; object will tip naturally under gravity.`
        );
      }

      // Compute average physical material parameters
      let avgRestitution = 0;
      let avgFriction = 0;
      for (const pm of partMassProps) {
        const w = pm.mass / totalMass;
        avgRestitution += pm.spec.restitution * w;
        avgFriction += pm.spec.friction * w;
      }

      // Ensure initial floor clearance isn't clipped below floorY
      let lowestY = Infinity;
      for (const c of colliders) {
        for (const v of c.hullVertices) {
          if (v.y < lowestY) lowestY = v.y;
        }
      }
      if (lowestY < this.floorY) {
        const lift = this.floorY - lowestY + 0.015;
        asset.rootGroup.position.y += lift;
      }

      onProgress(0.92, 'Stage 4/5 — Validating rigid-body & XPBD solver stability...');
      const world = new RigidSoftPhysicsWorld({
        rootGroup: asset.rootGroup,
        colliders,
        totalMass,
        comLocal,
        inertiaTensor,
        restitution: avgRestitution,
        friction: avgFriction,
        gravity: (aiSpec.enableGravity ?? true) ? this.gravity : 0,
        floorY: this.floorY,
        softChains
      });

      const validation = this._validatePhysics(world, colliders);
      warnings.push(...validation.warnings);
      if (!validation.valid) {
        errors.push(...validation.errors);
        return this._fail(errors, warnings);
      }

      const comWorld = comLocal.clone().add(asset.rootGroup.position);

      onProgress(1.0, 'Stage 4/5 — Physics & dynamics active.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: {
          world,
          colliders,
          totalMass,
          centerOfMass: { x: comWorld.x, y: comWorld.y, z: comWorld.z },
          comLocal: { x: comLocal.x, y: comLocal.y, z: comLocal.z },
          inertiaTensor,
          softChains,
          balanced: balanceCheck.balanced
        },
        metrics: {
          totalMassKg: Number(totalMass.toFixed(3)),
          colliderCount: colliders.length,
          softChainCount: softChains.length,
          balanced: balanceCheck.balanced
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

  async _queryGeminiPhysicsSpec(aiClient, asset, blueprint) {
    const parts = asset.parts.map(p => ({
      partId: p.id,
      name: p.name,
      role: p.role,
      materialType: p.materialSpec?.materialType,
      flexibilityHint: p.componentRef?.flexibility ?? 0
    }));

    const prompt = [
      'STAGE 4 — PHYSICS, MASS, COLLIDERS & DEFORMATION.',
      `Object: "${blueprint.label}" (${blueprint.category}).`,
      `Parts: ${JSON.stringify(parts)}`,
      '',
      'Assign realistic physical densities (kg/m^3), restitution, friction, and identify any flexible/soft parts (tails, tentacles, ears, cloth, springs).',
      'Call submit_physics_spec now.'
    ].join('\n');

    return aiClient.invokeStageTool('submit_physics_spec', prompt, [], 30000);
  }

  _resolvePartPhysics(part, blueprint, aiPart = null) {
    const matType = part.materialSpec?.materialType || 'stone_clay';
    const densityTable = {
      organic_skin: 985,
      scales: 1050,
      fur_feathers: 520,
      painted_metal: 2800,
      brushed_metal: 7600,
      wood: 680,
      stone_clay: 2100,
      rubber: 1150,
      ceramic_glass: 2450,
      fabric: 320
    };
    const frictionTable = {
      organic_skin: 0.65,
      scales: 0.55,
      fur_feathers: 0.72,
      painted_metal: 0.42,
      brushed_metal: 0.36,
      wood: 0.58,
      stone_clay: 0.75,
      rubber: 0.92,
      ceramic_glass: 0.25,
      fabric: 0.8
    };
    const restitutionTable = {
      organic_skin: 0.18,
      scales: 0.22,
      fur_feathers: 0.08,
      painted_metal: 0.28,
      brushed_metal: 0.32,
      wood: 0.24,
      stone_clay: 0.12,
      rubber: 0.58,
      ceramic_glass: 0.2,
      fabric: 0.05
    };

    const role = part.role || 'core';
    const flexHint = part.componentRef?.flexibility ?? 0;
    const isFlexible = aiPart?.isFlexible ?? (flexHint > 0.3 || role === 'tail' || role === 'wing');

    return {
      densityKgM3: THREE.MathUtils.clamp(Number(aiPart?.densityKgM3 ?? densityTable[matType] ?? 1000), 40, 12000),
      restitution: THREE.MathUtils.clamp(Number(aiPart?.restitution ?? restitutionTable[matType] ?? 0.2), 0.0, 0.85),
      friction: THREE.MathUtils.clamp(Number(aiPart?.friction ?? frictionTable[matType] ?? 0.6), 0.05, 0.98),
      isFlexible: Boolean(isFlexible),
      stiffness: THREE.MathUtils.clamp(Number(aiPart?.stiffness ?? (1 - flexHint * 0.7)), 0.08, 0.95)
    };
  }

  // ---------------------------------------------------------------------------
  // 1. Real 3D Incremental Convex Hull Generator
  // ---------------------------------------------------------------------------
  _buildConvexHull(geometry, warnings, partName) {
    const pos = geometry.getAttribute('position');
    const rawPts = [];
    const stride = Math.max(1, Math.floor(pos.count / 160));
    const seen = new Set();

    for (let i = 0; i < pos.count; i += stride) {
      const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
      const k = `${Math.round(x * 1000)}_${Math.round(y * 1000)}_${Math.round(z * 1000)}`;
      if (!seen.has(k)) {
        seen.add(k);
        rawPts.push(new THREE.Vector3(x, y, z));
      }
    }

    if (rawPts.length < 4) {
      warnings.push(`Part "${partName}" had <4 distinct vertices for convex hull; using bounding box hull.`);
      return this._boxHullFallback(geometry);
    }

    // Find extreme points for initial non-degenerate tetrahedron
    let minX = 0, maxX = 0;
    for (let i = 1; i < rawPts.length; i++) {
      if (rawPts[i].x < rawPts[minX].x) minX = i;
      if (rawPts[i].x > rawPts[maxX].x) maxX = i;
    }
    const p0 = rawPts[minX];
    const p1 = rawPts[maxX];
    if (p0.distanceToSquared(p1) < 1e-8) return this._boxHullFallback(geometry);

    const line = new THREE.Line3(p0, p1);
    const tmp = new THREE.Vector3();
    let p2Idx = -1, maxLineD2 = 0;
    for (let i = 0; i < rawPts.length; i++) {
      line.closestPointToPoint(rawPts[i], true, tmp);
      const d2 = rawPts[i].distanceToSquared(tmp);
      if (d2 > maxLineD2) { maxLineD2 = d2; p2Idx = i; }
    }
    if (p2Idx === -1 || maxLineD2 < 1e-8) return this._boxHullFallback(geometry);
    const p2 = rawPts[p2Idx];

    const planeNormal = new THREE.Vector3().subVectors(p1, p0).cross(new THREE.Vector3().subVectors(p2, p0)).normalize();
    let p3Idx = -1, maxPlaneD = 0;
    for (let i = 0; i < rawPts.length; i++) {
      const d = Math.abs(tmp.subVectors(rawPts[i], p0).dot(planeNormal));
      if (d > maxPlaneD) { maxPlaneD = d; p3Idx = i; }
    }
    if (p3Idx === -1 || maxPlaneD < 1e-5) return this._boxHullFallback(geometry);
    const p3 = rawPts[p3Idx];

    // Initial 4 faces of tetrahedron oriented outward
    const tetVerts = [p0, p1, p2, p3];
    const tetCenter = new THREE.Vector3().add(p0).add(p1).add(p2).add(p3).multiplyScalar(0.25);

    const makeFace = (a, b, c) => {
      const n = new THREE.Vector3().subVectors(b, a).cross(new THREE.Vector3().subVectors(c, a)).normalize();
      if (n.dot(new THREE.Vector3().subVectors(a, tetCenter)) < 0) {
        return { a, b: c, c: b, n: n.negate(), d: -n.dot(a) };
      }
      return { a, b, c, n, d: -n.dot(a) };
    };

    let faces = [
      makeFace(p0, p1, p2),
      makeFace(p0, p1, p3),
      makeFace(p1, p2, p3),
      makeFace(p2, p0, p3)
    ];

    const eps = 1e-5;
    for (const pt of rawPts) {
      if (pt === p0 || pt === p1 || pt === p2 || pt === p3) continue;

      const visible = [];
      const hidden = [];
      for (const f of faces) {
        if (f.n.dot(pt) + f.d > eps) visible.push(f);
        else hidden.push(f);
      }
      if (visible.length === 0) continue;

      // Horizon edges: edges belonging to exactly 1 visible face
      const edgeMap = new Map();
      const vecKey = (v) => `${v.x.toFixed(5)}_${v.y.toFixed(5)}_${v.z.toFixed(5)}`;
      const toggleEdge = (u, v) => {
        const ku = vecKey(u), kv = vecKey(v);
        const undir = ku < kv ? `${ku}|${kv}` : `${kv}|${ku}`;
        if (edgeMap.has(undir)) edgeMap.delete(undir);
        else edgeMap.set(undir, [u, v]);
      };

      for (const f of visible) {
        toggleEdge(f.a, f.b);
        toggleEdge(f.b, f.c);
        toggleEdge(f.c, f.a);
      }

      faces = hidden;
      for (const [u, v] of edgeMap.values()) {
        faces.push(makeFace(u, v, pt));
      }
    }

    // Extract deduplicated hull vertices & indexed triangles
    const hullVerts = [];
    const hullTris = [];
    const vIdxMap = new Map();
    const getVertIdx = (v) => {
      const k = `${v.x.toFixed(5)}_${v.y.toFixed(5)}_${v.z.toFixed(5)}`;
      let idx = vIdxMap.get(k);
      if (idx === undefined) {
        idx = hullVerts.length;
        hullVerts.push(v.clone());
        vIdxMap.set(k, idx);
      }
      return idx;
    };

    for (const f of faces) {
      hullTris.push([getVertIdx(f.a), getVertIdx(f.b), getVertIdx(f.c)]);
    }

    return { vertices: hullVerts, triangles: hullTris };
  }

  _boxHullFallback(geometry) {
    geometry.computeBoundingBox();
    const b = geometry.boundingBox;
    const min = b.min, max = b.max;
    const vertices = [
      new THREE.Vector3(min.x, min.y, min.z),
      new THREE.Vector3(max.x, min.y, min.z),
      new THREE.Vector3(max.x, max.y, min.z),
      new THREE.Vector3(min.x, max.y, min.z),
      new THREE.Vector3(min.x, min.y, max.z),
      new THREE.Vector3(max.x, min.y, max.z),
      new THREE.Vector3(max.x, max.y, max.z),
      new THREE.Vector3(min.x, max.y, max.z)
    ];
    const triangles = [
      [0, 2, 1], [0, 3, 2],
      [4, 5, 6], [4, 6, 7],
      [0, 1, 5], [0, 5, 4],
      [2, 3, 7], [2, 7, 6],
      [1, 2, 6], [1, 6, 5],
      [3, 0, 4], [3, 4, 7]
    ];
    return { vertices, triangles };
  }

  // ---------------------------------------------------------------------------
  // 2. Exact Canonical Tetrahedron Volume, COM & 3x3 Inertia Tensor
  // ---------------------------------------------------------------------------
  _computeTetrahedralMassProperties(geometry, hull, density, warnings, partName) {
    // Use closed mesh triangles if watertight enough, or convex hull fallback
    const pos = geometry.getAttribute('position');
    const idx = geometry.getIndex();

    const evalMesh = (getTri) => {
      let volSum = 0;
      const comSum = new THREE.Vector3();
      // Covariance accumulators for canonical tetrahedron inertia (Blow & Biven 2004)
      let cxx = 0, cyy = 0, czz = 0, cxy = 0, cxz = 0, cyz = 0;
      const v0 = new THREE.Vector3(), v1 = new THREE.Vector3(), v2 = new THREE.Vector3();
      const cross = new THREE.Vector3();

      for (let t = 0; ; t++) {
        const ok = getTri(t, v0, v1, v2);
        if (!ok) break;
        cross.crossVectors(v1, v2);
        const detJ = v0.dot(cross);
        const tetVol = detJ / 6.0;
        volSum += tetVol;

        comSum.x += (v0.x + v1.x + v2.x) * 0.25 * tetVol;
        comSum.y += (v0.y + v1.y + v2.y) * 0.25 * tetVol;
        comSum.z += (v0.z + v1.z + v2.z) * 0.25 * tetVol;

        const w = detJ / 120.0;
        const sx = v0.x + v1.x + v2.x;
        const sy = v0.y + v1.y + v2.y;
        const sz = v0.z + v1.z + v2.z;

        cxx += w * (v0.x * v0.x + v1.x * v1.x + v2.x * v2.x + sx * sx);
        cyy += w * (v0.y * v0.y + v1.y * v1.y + v2.y * v2.y + sy * sy);
        czz += w * (v0.z * v0.z + v1.z * v1.z + v2.z * v2.z + sz * sz);
        cxy += w * (v0.x * v0.y + v1.x * v1.y + v2.x * v2.y + sx * sy);
        cxz += w * (v0.x * v0.z + v1.x * v1.z + v2.x * v2.z + sx * sz);
        cyz += w * (v0.y * v0.z + v1.y * v1.z + v2.y * v2.z + sy * sz);
      }
      return { volSum, comSum, cxx, cyy, czz, cxy, cxz, cyz };
    };

    let res = null;
    if (pos && idx) {
      const arr = idx.array;
      const triCount = Math.floor(arr.length / 3);
      res = evalMesh((t, v0, v1, v2) => {
        if (t >= triCount) return false;
        const i0 = arr[t * 3], i1 = arr[t * 3 + 1], i2 = arr[t * 3 + 2];
        v0.fromBufferAttribute(pos, i0);
        v1.fromBufferAttribute(pos, i1);
        v2.fromBufferAttribute(pos, i2);
        return true;
      });
    }

    // Fallback to convex hull if mesh wasn't closed/positive volume
    if (!res || res.volSum <= 1e-7) {
      warnings.push(`Using convex hull volume integration for "${partName}".`);
      res = evalMesh((t, v0, v1, v2) => {
        if (t >= hull.triangles.length) return false;
        const tri = hull.triangles[t];
        v0.copy(hull.vertices[tri[0]]);
        v1.copy(hull.vertices[tri[1]]);
        v2.copy(hull.vertices[tri[2]]);
        return true;
      });
    }

    const volume = Math.max(1e-5, Math.abs(res.volSum));
    const mass = Math.max(0.02, volume * density);
    const com = res.volSum > 1e-7
      ? res.comSum.divideScalar(res.volSum)
      : geometry.boundingBox.getCenter(new THREE.Vector3());

    // Shift second moments from origin to part COM via parallel axis theorem
    const IxxOrigin = density * (res.cyy + res.czz);
    const IyyOrigin = density * (res.cxx + res.czz);
    const IzzOrigin = density * (res.cxx + res.cyy);
    const IxyOrigin = -density * res.cxy;
    const IxzOrigin = -density * res.cxz;
    const IyzOrigin = -density * res.cyz;

    const Ixx = Math.max(1e-5, IxxOrigin - mass * (com.y * com.y + com.z * com.z));
    const Iyy = Math.max(1e-5, IyyOrigin - mass * (com.x * com.x + com.z * com.z));
    const Izz = Math.max(1e-5, IzzOrigin - mass * (com.x * com.x + com.y * com.y));
    const Ixy = IxyOrigin + mass * com.x * com.y;
    const Ixz = IxzOrigin + mass * com.x * com.z;
    const Iyz = IyzOrigin + mass * com.y * com.z;

    return {
      volume,
      mass,
      com,
      inertiaLocal: [
        [Ixx, Ixy, Ixz],
        [Ixy, Iyy, Iyz],
        [Ixz, Iyz, Izz]
      ]
    };
  }

  _combineInertiaTensor(partMassProps, totalCOM) {
    const I = [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0]
    ];

    for (const pm of partMassProps) {
      const d = new THREE.Vector3().subVectors(pm.com, totalCOM);
      const d2 = d.lengthSq();
      const m = pm.mass;
      const loc = pm.inertiaLocal;

      I[0][0] += loc[0][0] + m * (d2 - d.x * d.x);
      I[1][1] += loc[1][1] + m * (d2 - d.y * d.y);
      I[2][2] += loc[2][2] + m * (d2 - d.z * d.z);
      I[0][1] += loc[0][1] - m * d.x * d.y;
      I[0][2] += loc[0][2] - m * d.x * d.z;
      I[1][2] += loc[1][2] - m * d.y * d.z;
    }
    I[1][0] = I[0][1];
    I[2][0] = I[0][2];
    I[2][1] = I[1][2];

    I[0][0] = Math.max(1e-4, I[0][0]);
    I[1][1] = Math.max(1e-4, I[1][1]);
    I[2][2] = Math.max(1e-4, I[2][2]);
    return I;
  }

  // ---------------------------------------------------------------------------
  // 3. Static Balance Analysis (COM Projection vs Base Support Convex Polygon)
  // ---------------------------------------------------------------------------
  _evaluateStaticBalance(colliders, com) {
    let minY = Infinity;
    const allPts = [];
    for (const c of colliders) {
      for (const v of c.hullVertices) {
        allPts.push(v);
        if (v.y < minY) minY = v.y;
      }
    }
    const baseBand = 0.045;
    const support2D = allPts
      .filter(v => v.y <= minY + baseBand)
      .map(v => ({ x: v.x, y: v.z }));

    if (support2D.length < 3) {
      return { balanced: false, overhangMeters: 0.1 };
    }

    // 2D Convex Hull of base footprint
    const sorted = support2D.slice().sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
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
    const hull = lower.concat(upper);
    if (hull.length < 3) return { balanced: false, overhangMeters: 0.08 };

    // Point-in-convex-polygon test + signed distance margin
    const px = com.x, py = com.z;
    let maxOutside = -Infinity;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i];
      const b = hull[(i + 1) % hull.length];
      const ex = b.x - a.x, ey = b.y - a.y;
      const len = Math.max(1e-6, Math.hypot(ex, ey));
      // Outward right-hand normal of CCW polygon
      const nx = ey / len, ny = -ex / len;
      const dist = (px - a.x) * nx + (py - a.y) * ny;
      if (dist > maxOutside) maxOutside = dist;
    }

    return {
      balanced: maxOutside <= 0.005,
      overhangMeters: Math.max(0, maxOutside)
    };
  }

  // ---------------------------------------------------------------------------
  // 4. XPBD Soft-Body Chain Builder for Flexible Structures
  // ---------------------------------------------------------------------------
  _createXPBDSoftChain(part, stiffness) {
    const spine = part.componentRef?.spinePoints;
    const posAttr = part.geometry.getAttribute('position');
    if (!spine || spine.length < 2 || !posAttr || posAttr.count === 0) return null;

    // Resample 6 simulation nodes along the spine
    const nodeCount = Math.min(8, Math.max(4, spine.length));
    const curve = new THREE.CatmullRomCurve3(spine.map(p => new THREE.Vector3(p.x, p.y, p.z)));
    const nodes = [];
    const restLengths = [];

    for (let i = 0; i < nodeCount; i++) {
      const p = curve.getPoint(i / (nodeCount - 1));
      nodes.push({
        rest: p.clone(),
        pos: p.clone(),
        prev: p.clone(),
        invMass: i === 0 ? 0.0 : 1.0 // Pin root attachment end
      });
    }
    for (let i = 0; i < nodeCount - 1; i++) {
      restLengths.push(Math.max(0.01, nodes[i].rest.distanceTo(nodes[i + 1].rest)));
    }

    // Store rest positions and bind each mesh vertex to its closest spine segment
    const restVerts = new Float32Array(posAttr.array);
    const bindings = new Array(posAttr.count);
    const vTmp = new THREE.Vector3();
    const segLine = new THREE.Line3();
    const closest = new THREE.Vector3();

    for (let v = 0; v < posAttr.count; v++) {
      vTmp.fromBufferAttribute(posAttr, v);
      let bestSeg = 0;
      let bestT = 0;
      let bestD2 = Infinity;

      for (let s = 0; s < nodeCount - 1; s++) {
        segLine.set(nodes[s].rest, nodes[s + 1].rest);
        const t = segLine.closestPointToPointParameter(vTmp, true);
        segLine.at(t, closest);
        const d2 = vTmp.distanceToSquared(closest);
        if (d2 < bestD2) {
          bestD2 = d2;
          bestSeg = s;
          bestT = t;
        }
      }
      bindings[v] = { seg: bestSeg, t: bestT };
    }

    return {
      partId: part.id,
      mesh: part.mesh,
      geometry: part.geometry,
      restVerts,
      bindings,
      nodes,
      restLengths,
      stiffness,
      enabled: true
    };
  }

  _validatePhysics(world, colliders) {
    const errors = [];
    const warnings = [];
    if (!world || !(world.totalMass > 0)) {
      errors.push('Physics world mass is invalid.');
    }
    if (!colliders || colliders.length === 0) {
      errors.push('Zero collision hulls generated.');
    }
    for (let i = 0; i < 3; i++) {
      if (!(world.inertiaTensor[i][i] > 0) || !Number.isFinite(world.inertiaTensor[i][i])) {
        errors.push(`Invalid inertia diagonal I[${i}][${i}].`);
      }
    }
    return { valid: errors.length === 0, errors, warnings };
  }
}

/**
 * RigidSoftPhysicsWorld
 * ---------------------
 * Deterministic real-time rigid-body impulse solver (rotating around exact COM)
 * coupled with XPBD soft-body secondary deformation chains.
 */
class RigidSoftPhysicsWorld {
  constructor({
    rootGroup,
    colliders,
    totalMass,
    comLocal,
    inertiaTensor,
    restitution,
    friction,
    gravity,
    floorY,
    softChains
  }) {
    this.rootGroup = rootGroup;
    this.colliders = colliders;
    this.totalMass = totalMass;
    this.invMass = 1 / totalMass;
    this.comLocal = comLocal.clone();
    this.inertiaTensor = inertiaTensor;
    this.invInertiaLocal = new THREE.Matrix3().set(
      1 / inertiaTensor[0][0], 0, 0,
      0, 1 / inertiaTensor[1][1], 0,
      0, 0, 1 / inertiaTensor[2][2]
    );
    this.restitution = restitution;
    this.friction = friction;
    this.gravity = gravity;
    this.floorY = floorY;
    this.softChains = softChains || [];

    // World COM state
    this.orientation = rootGroup.quaternion.clone();
    this.comPosition = this.comLocal.clone().applyQuaternion(this.orientation).add(rootGroup.position);
    this.linearVelocity = new THREE.Vector3(0, 0, 0);
    this.angularVelocity = new THREE.Vector3(0, 0, 0);

    this.sleeping = false;
    this.sleepCounter = 0;
    this.disposed = false;
    this.externalControlLocked = false;
  }

  disableSoftChainForPart(partId) {
    for (const c of this.softChains) {
      if (c.partId === partId) c.enabled = false;
    }
  }

  applyImpulse(worldImpulse, worldPoint = null) {
    this.sleeping = false;
    this.sleepCounter = 0;
    this.linearVelocity.addScaledVector(worldImpulse, this.invMass);
    if (worldPoint) {
      const r = new THREE.Vector3().subVectors(worldPoint, this.comPosition);
      const torqueImpulse = new THREE.Vector3().crossVectors(r, worldImpulse);
      const invIWorld = this._getWorldInvInertia();
      this.angularVelocity.add(torqueImpulse.applyMatrix3(invIWorld));
    }
  }

  _getWorldInvInertia() {
    const R = new THREE.Matrix3().setFromMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(this.orientation));
    const RT = R.clone().transpose();
    return R.multiply(this.invInertiaLocal).multiply(RT);
  }

  step(dt) {
    if (this.disposed || dt <= 0) return;
    const subSteps = 2;
    const h = Math.min(0.033, dt) / subSteps;

    if (!this.externalControlLocked && !this.sleeping) {
      for (let s = 0; s < subSteps; s++) {
        this._stepRigid(h);
      }
      this._syncRootGroupTransform();
    }

    // Update XPBD soft-body chains for flexible unrigged parts
    for (const chain of this.softChains) {
      if (chain.enabled) {
        this._stepXPBDChain(chain, Math.min(0.033, dt));
      }
    }
  }

  _stepRigid(h) {
    // 1. Apply gravity + mild aerodynamic damping
    this.linearVelocity.y += this.gravity * h;
    this.linearVelocity.multiplyScalar(Math.max(0, 1 - 0.15 * h));
    this.angularVelocity.multiplyScalar(Math.max(0, 1 - 0.85 * h));

    // 2. Integrate position & orientation
    this.comPosition.addScaledVector(this.linearVelocity, h);
    const angSpeed = this.angularVelocity.length();
    if (angSpeed > 1e-6) {
      const axis = this.angularVelocity.clone().divideScalar(angSpeed);
      const dq = new THREE.Quaternion().setFromAxisAngle(axis, angSpeed * h);
      this.orientation.premultiply(dq).normalize();
    }

    // 3. Floor collision detection & sequential impulse resolution over convex hull vertices
    const invIWorld = this._getWorldInvInertia();
    const rotMat = new THREE.Matrix4().makeRotationFromQuaternion(this.orientation);
    const rootPos = this.comLocal.clone().applyQuaternion(this.orientation).negate().add(this.comPosition);

    const wPt = new THREE.Vector3();
    const r = new THREE.Vector3();
    const velAtPt = new THREE.Vector3();
    const normal = new THREE.Vector3(0, 1, 0);

    let maxPenetration = 0;
    let hadContact = false;

    for (const col of this.colliders) {
      for (const lv of col.hullVertices) {
        wPt.copy(lv).applyMatrix4(rotMat).add(rootPos);
        if (wPt.y < this.floorY) {
          hadContact = true;
          const pen = this.floorY - wPt.y;
          if (pen > maxPenetration) maxPenetration = pen;

          r.subVectors(wPt, this.comPosition);
          velAtPt.copy(this.linearVelocity).add(new THREE.Vector3().crossVectors(this.angularVelocity, r));

          const vn = velAtPt.y;
          if (vn < 0) {
            const rCrossN = new THREE.Vector3().crossVectors(r, normal);
            const angTerm = rCrossN.clone().applyMatrix3(invIWorld).cross(r).dot(normal);
            const denom = this.invMass + angTerm;
            const e = Math.abs(vn) > 0.45 ? this.restitution : 0.0;
            const jn = -(1 + e) * vn / Math.max(1e-6, denom);

            const imp = normal.clone().multiplyScalar(jn);
            this.linearVelocity.addScaledVector(imp, this.invMass);
            const angImp = new THREE.Vector3().crossVectors(r, imp).applyMatrix3(invIWorld);
            this.angularVelocity.add(angImp);

            // Coulomb tangential friction
            const vt = velAtPt.clone().addScaledVector(normal, -vn);
            const vtLen = vt.length();
            if (vtLen > 1e-4) {
              const tDir = vt.divideScalar(vtLen);
              const rCrossT = new THREE.Vector3().crossVectors(r, tDir);
              const tAngTerm = rCrossT.clone().applyMatrix3(invIWorld).cross(r).dot(tDir);
              const tDenom = this.invMass + tAngTerm;
              let jt = -vtLen / Math.max(1e-6, tDenom);
              const maxF = this.friction * jn;
              jt = THREE.MathUtils.clamp(jt, -maxF, maxF);
              const fImp = tDir.multiplyScalar(jt);
              this.linearVelocity.addScaledVector(fImp, this.invMass);
              this.angularVelocity.add(new THREE.Vector3().crossVectors(r, fImp).applyMatrix3(invIWorld));
            }
          }
        }
      }
    }

    if (maxPenetration > 0) {
      this.comPosition.y += maxPenetration * 0.85;
    }

    // Sleep detection when settled cleanly on floor
    if (hadContact && this.linearVelocity.lengthSq() < 0.0008 && this.angularVelocity.lengthSq() < 0.002) {
      this.sleepCounter++;
      if (this.sleepCounter > 35) {
        this.linearVelocity.set(0, 0, 0);
        this.angularVelocity.set(0, 0, 0);
        this.sleeping = true;
      }
    } else {
      this.sleepCounter = 0;
    }
  }

  _syncRootGroupTransform() {
    this.rootGroup.quaternion.copy(this.orientation);
    this.rootGroup.position
      .copy(this.comLocal)
      .applyQuaternion(this.orientation)
      .negate()
      .add(this.comPosition);
  }

  _stepXPBDChain(chain, dt) {
    const nodes = chain.nodes;
    const n = nodes.length;
    const invStiffness = 1 - chain.stiffness;
    const compliance = 0.0005 + invStiffness * 0.025;
    const alpha = compliance / Math.max(1e-5, dt * dt);

    // Local gravity direction transformed into mesh local frame
    const localGrav = new THREE.Vector3(0, this.gravity * 0.18 * invStiffness, 0)
      .applyQuaternion(this.orientation.clone().invert());

    for (let i = 1; i < n; i++) {
      const node = nodes[i];
      const vel = new THREE.Vector3().subVectors(node.pos, node.prev).multiplyScalar(0.92);
      node.prev.copy(node.pos);
      node.pos.add(vel).addScaledVector(localGrav, dt * dt);
      // Elastic shape-memory return toward rest pose
      node.pos.lerp(node.rest, Math.min(1, dt * (2.5 + chain.stiffness * 10)));
    }

    // XPBD distance constraint projection
    const diff = new THREE.Vector3();
    for (let iter = 0; iter < 4; iter++) {
      for (let i = 0; i < n - 1; i++) {
        const a = nodes[i], b = nodes[i + 1];
        const wSum = a.invMass + b.invMass;
        if (wSum <= 0) continue;
        diff.subVectors(b.pos, a.pos);
        const len = diff.length();
        if (len < 1e-6) continue;
        const c = len - chain.restLengths[i];
        const lambda = -c / (wSum + alpha);
        const corr = diff.multiplyScalar(lambda / len);
        if (a.invMass > 0) a.pos.addScaledVector(corr, -a.invMass);
        if (b.invMass > 0) b.pos.addScaledVector(corr, b.invMass);
      }
    }

    // Apply spine chain delta smoothly onto bound mesh vertices
    const posAttr = chain.geometry.getAttribute('position');
    const restVerts = chain.restVerts;
    const d0 = new THREE.Vector3();
    const d1 = new THREE.Vector3();
    const delta = new THREE.Vector3();

    for (let v = 0; v < posAttr.count; v++) {
      const b = chain.bindings[v];
      d0.subVectors(nodes[b.seg].pos, nodes[b.seg].rest);
      d1.subVectors(nodes[b.seg + 1].pos, nodes[b.seg + 1].rest);
      delta.lerpVectors(d0, d1, b.t);
      const v3 = v * 3;
      posAttr.setXYZ(v, restVerts[v3] + delta.x, restVerts[v3 + 1] + delta.y, restVerts[v3 + 2] + delta.z);
    }
    posAttr.needsUpdate = true;
  }

  dispose() {
    this.disposed = true;
    this.softChains = [];
  }
}
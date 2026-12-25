import * as THREE from 'three';

/**
 * PhysicsEngine (Stage 4 — Physics & Dynamics)
 * --------------------------------------------
 * Computes exact physical properties (3D convex hull colliders, volumetric mass,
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

  async process(input, context = {}) {
    const warnings = [];
    const errors = [];
    const onProgress = context.onProgress || (() => {});

    try {
      const { asset, blueprint } = input || {};
      if (!asset || !Array.isArray(asset.parts) || asset.parts.length === 0) {
        errors.push('Invalid RefinedAsset supplied to PhysicsEngine.');
        return this._fail(errors, warnings);
      }

      const colliders = [];
      const partMassProps = [];
      const softChains = [];

      let totalMass = 0;
      const weightedCOM = new THREE.Vector3(0, 0, 0);

      for (let i = 0; i < asset.parts.length; i++) {
        const part = asset.parts[i];
        onProgress(0.2 + (i / asset.parts.length) * 0.5, `Stage 4/5 — Building convex hull & inertia for "${part.name}"...`);

        const pSpec = this._resolvePartPhysics(part, blueprint);
        const hull = this._buildConvexHull(part.geometry, warnings, part.name);

        colliders.push({
          partId: part.id,
          name: part.name,
          hullVertices: hull.vertices,
          hullTriangles: hull.triangles,
          restitution: pSpec.restitution,
          friction: pSpec.friction
        });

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

      onProgress(0.8, 'Stage 4/5 — Computing composite inertia tensor & balance...');
      const inertiaTensor = this._combineInertiaTensor(partMassProps, comLocal);
      const balanceCheck = this._evaluateStaticBalance(colliders, comLocal);

      if (!balanceCheck.balanced) {
        warnings.push(
          `Center of mass overhangs base support by ${balanceCheck.overhangMeters.toFixed(3)}m; object will tilt naturally.`
        );
      }

      let avgRestitution = 0;
      let avgFriction = 0;
      for (const pm of partMassProps) {
        const w = pm.mass / totalMass;
        avgRestitution += pm.spec.restitution * w;
        avgFriction += pm.spec.friction * w;
      }

      let lowestY = Infinity;
      for (const c of colliders) {
        for (const v of c.hullVertices) {
          if (v.y < lowestY) lowestY = v.y;
        }
      }
      if (lowestY < this.floorY) {
        asset.rootGroup.position.y += (this.floorY - lowestY + 0.015);
      }

      const world = new RigidSoftPhysicsWorld({
        rootGroup: asset.rootGroup,
        colliders,
        totalMass,
        comLocal,
        inertiaTensor,
        restitution: avgRestitution,
        friction: avgFriction,
        gravity: this.gravity,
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

  _resolvePartPhysics(part, blueprint) {
    const isHardBevel = blueprint?.inflationMode === 'hard_bevel';
    const flexHint = part.componentRef?.flexibility ?? 0;
    const role = part.role || 'core';
    const isFlexible = flexHint > 0.28 || role === 'tail' || role === 'wing';

    return {
      densityKgM3: isHardBevel ? 1850 : 980,
      restitution: isHardBevel ? 0.24 : 0.16,
      friction: isHardBevel ? 0.52 : 0.68,
      isFlexible,
      stiffness: THREE.MathUtils.clamp(1 - flexHint * 0.65, 0.15, 0.92)
    };
  }

  // ---------------------------------------------------------------------------
  // 1. 3D Incremental Convex Hull Generator
  // ---------------------------------------------------------------------------
  _buildConvexHull(geometry, warnings, partName) {
    const pos = geometry.getAttribute('position');
    const rawPts = [];
    const stride = Math.max(1, Math.floor(pos.count / 140));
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

    let minX = 0, maxX = 0;
    for (let i = 1; i < rawPts.length; i++) {
      if (rawPts[i].x < rawPts[minX].x) minX = i;
      if (rawPts[i].x > rawPts[maxX].x) maxX = i;
    }
    const p0 = rawPts[minX], p1 = rawPts[maxX];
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
      const visible = [], hidden = [];
      for (const f of faces) {
        if (f.n.dot(pt) + f.d > eps) visible.push(f);
        else hidden.push(f);
      }
      if (visible.length === 0) continue;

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

    if (faces.length < 4) return this._boxHullFallback(geometry);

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
  // 2. Canonical Tetrahedron Volume, COM & 3x3 Inertia Tensor
  // ---------------------------------------------------------------------------
  _computeTetrahedralMassProperties(geometry, hull, density, warnings, partName) {
    const pos = geometry.getAttribute('position');
    const idx = geometry.getIndex();

    const evalMesh = (getTri) => {
      let volSum = 0;
      const comSum = new THREE.Vector3();
      let cxx = 0, cyy = 0, czz = 0, cxy = 0, cxz = 0, cyz = 0;
      const v0 = new THREE.Vector3(), v1 = new THREE.Vector3(), v2 = new THREE.Vector3();
      const cross = new THREE.Vector3();

      for (let t = 0; ; t++) {
        if (!getTri(t, v0, v1, v2)) break;
        cross.crossVectors(v1, v2);
        const detJ = v0.dot(cross);
        const tetVol = detJ / 6.0;
        volSum += tetVol;

        comSum.x += (v0.x + v1.x + v2.x) * 0.25 * tetVol;
        comSum.y += (v0.y + v1.y + v2.y) * 0.25 * tetVol;
        comSum.z += (v0.z + v1.z + v2.z) * 0.25 * tetVol;

        const w = detJ / 120.0;
        const sx = v0.x + v1.x + v2.x, sy = v0.y + v1.y + v2.y, sz = v0.z + v1.z + v2.z;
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
        v0.fromBufferAttribute(pos, arr[t * 3]);
        v1.fromBufferAttribute(pos, arr[t * 3 + 1]);
        v2.fromBufferAttribute(pos, arr[t * 3 + 2]);
        return true;
      });
    }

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

    const Ixx = Math.max(1e-5, density * (res.cyy + res.czz) - mass * (com.y * com.y + com.z * com.z));
    const Iyy = Math.max(1e-5, density * (res.cxx + res.czz) - mass * (com.x * com.x + com.z * com.z));
    const Izz = Math.max(1e-5, density * (res.cxx + res.cyy) - mass * (com.x * com.x + com.y * com.y));
    const Ixy = -density * res.cxy + mass * com.x * com.y;
    const Ixz = -density * res.cxz + mass * com.x * com.z;
    const Iyz = -density * res.cyz + mass * com.y * com.z;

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
    const I = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    for (const pm of partMassProps) {
      const d = new THREE.Vector3().subVectors(pm.com, totalCOM);
      const d2 = d.lengthSq(), m = pm.mass, loc = pm.inertiaLocal;
      I[0][0] += loc[0][0] + m * (d2 - d.x * d.x);
      I[1][1] += loc[1][1] + m * (d2 - d.y * d.y);
      I[2][2] += loc[2][2] + m * (d2 - d.z * d.z);
      I[0][1] += loc[0][1] - m * d.x * d.y;
      I[0][2] += loc[0][2] - m * d.x * d.z;
      I[1][2] += loc[1][2] - m * d.y * d.z;
    }
    I[1][0] = I[0][1]; I[2][0] = I[0][2]; I[2][1] = I[1][2];
    I[0][0] = Math.max(1e-4, I[0][0]);
    I[1][1] = Math.max(1e-4, I[1][1]);
    I[2][2] = Math.max(1e-4, I[2][2]);
    return I;
  }

  _evaluateStaticBalance(colliders, com) {
    let minY = Infinity;
    const allPts = [];
    for (const c of colliders) {
      for (const v of c.hullVertices) {
        allPts.push(v);
        if (v.y < minY) minY = v.y;
      }
    }
    const support2D = allPts
      .filter(v => v.y <= minY + 0.045)
      .map(v => ({ x: v.x, y: v.z }));

    if (support2D.length < 3) return { balanced: false, overhangMeters: 0.1 };

    const sorted = support2D.slice().sort((a, b) => (a.x === b.x ? a.y - b.y : a.x - b.x));
    const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lower = [], upper = [];
    for (const p of sorted) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    for (let i = sorted.length - 1; i >= 0; i--) {
      const p = sorted[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    lower.pop(); upper.pop();
    const hull = lower.concat(upper);
    if (hull.length < 3) return { balanced: false, overhangMeters: 0.08 };

    let maxOutside = -Infinity;
    for (let i = 0; i < hull.length; i++) {
      const a = hull[i], b = hull[(i + 1) % hull.length];
      const ex = b.x - a.x, ey = b.y - a.y, len = Math.max(1e-6, Math.hypot(ex, ey));
      const dist = (com.x - a.x) * (ey / len) + (com.z - a.y) * (-ex / len);
      if (dist > maxOutside) maxOutside = dist;
    }

    return { balanced: maxOutside <= 0.005, overhangMeters: Math.max(0, maxOutside) };
  }

  _createXPBDSoftChain(part, stiffness) {
    const spine = part.componentRef?.spinePoints;
    const posAttr = part.geometry.getAttribute('position');
    if (!spine || spine.length < 2 || !posAttr || posAttr.count === 0) return null;

    const nodeCount = Math.min(8, Math.max(4, spine.length));
    const curve = new THREE.CatmullRomCurve3(spine.map(p => new THREE.Vector3(p.x, p.y, p.z)));
    const nodes = [], restLengths = [];

    for (let i = 0; i < nodeCount; i++) {
      const p = curve.getPoint(i / (nodeCount - 1));
      nodes.push({ rest: p.clone(), pos: p.clone(), prev: p.clone(), invMass: i === 0 ? 0.0 : 1.0 });
    }
    for (let i = 0; i < nodeCount - 1; i++) {
      restLengths.push(Math.max(0.01, nodes[i].rest.distanceTo(nodes[i + 1].rest)));
    }

    const restVerts = new Float32Array(posAttr.array);
    const bindings = new Array(posAttr.count);
    const vTmp = new THREE.Vector3(), segLine = new THREE.Line3(), closest = new THREE.Vector3();

    for (let v = 0; v < posAttr.count; v++) {
      vTmp.fromBufferAttribute(posAttr, v);
      let bestSeg = 0, bestT = 0, bestD2 = Infinity;
      for (let s = 0; s < nodeCount - 1; s++) {
        segLine.set(nodes[s].rest, nodes[s + 1].rest);
        const t = segLine.closestPointToPointParameter(vTmp, true);
        segLine.at(t, closest);
        const d2 = vTmp.distanceToSquared(closest);
        if (d2 < bestD2) { bestD2 = d2; bestSeg = s; bestT = t; }
      }
      bindings[v] = { seg: bestSeg, t: bestT };
    }

    return { partId: part.id, mesh: part.mesh, geometry: part.geometry, restVerts, bindings, nodes, restLengths, stiffness, enabled: true };
  }

  _validatePhysics(world, colliders) {
    const errors = [], warnings = [];
    if (!world || !(world.totalMass > 0)) errors.push('Physics world mass is invalid.');
    if (!colliders || colliders.length === 0) errors.push('Zero collision hulls generated.');
    for (let i = 0; i < 3; i++) {
      if (!(world.inertiaTensor[i][i] > 0) || !Number.isFinite(world.inertiaTensor[i][i])) {
        errors.push(`Invalid inertia diagonal I[${i}][${i}].`);
      }
    }
    return { valid: errors.length === 0, errors, warnings };
  }
}

class RigidSoftPhysicsWorld {
  constructor({
    rootGroup, colliders, totalMass, comLocal, inertiaTensor,
    restitution, friction, gravity, floorY, softChains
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
      for (let s = 0; s < subSteps; s++) this._stepRigid(h);
      this._syncRootGroupTransform();
    }

    for (const chain of this.softChains) {
      if (chain.enabled) this._stepXPBDChain(chain, Math.min(0.033, dt));
    }
  }

  _stepRigid(h) {
    this.linearVelocity.y += this.gravity * h;
    this.linearVelocity.multiplyScalar(Math.max(0, 1 - 0.15 * h));
    this.angularVelocity.multiplyScalar(Math.max(0, 1 - 0.85 * h));

    this.comPosition.addScaledVector(this.linearVelocity, h);
    const angSpeed = this.angularVelocity.length();
    if (angSpeed > 1e-6) {
      const axis = this.angularVelocity.clone().divideScalar(angSpeed);
      this.orientation.premultiply(new THREE.Quaternion().setFromAxisAngle(axis, angSpeed * h)).normalize();
    }

    const invIWorld = this._getWorldInvInertia();
    const rotMat = new THREE.Matrix4().makeRotationFromQuaternion(this.orientation);
    const rootPos = this.comLocal.clone().applyQuaternion(this.orientation).negate().add(this.comPosition);

    const wPt = new THREE.Vector3(), r = new THREE.Vector3(), velAtPt = new THREE.Vector3();
    const normal = new THREE.Vector3(0, 1, 0);
    let maxPenetration = 0, hadContact = false;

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
            const jn = -(1 + (Math.abs(vn) > 0.45 ? this.restitution : 0.0)) * vn / Math.max(1e-6, this.invMass + angTerm);

            const imp = normal.clone().multiplyScalar(jn);
            this.linearVelocity.addScaledVector(imp, this.invMass);
            this.angularVelocity.add(new THREE.Vector3().crossVectors(r, imp).applyMatrix3(invIWorld));

            const vt = velAtPt.clone().addScaledVector(normal, -vn);
            const vtLen = vt.length();
            if (vtLen > 1e-4) {
              const tDir = vt.divideScalar(vtLen);
              const rCrossT = new THREE.Vector3().crossVectors(r, tDir);
              const tAngTerm = rCrossT.clone().applyMatrix3(invIWorld).cross(r).dot(tDir);
              const jt = THREE.MathUtils.clamp(-vtLen / Math.max(1e-6, this.invMass + tAngTerm), -this.friction * jn, this.friction * jn);
              const fImp = tDir.multiplyScalar(jt);
              this.linearVelocity.addScaledVector(fImp, this.invMass);
              this.angularVelocity.add(new THREE.Vector3().crossVectors(r, fImp).applyMatrix3(invIWorld));
            }
          }
        }
      }
    }

    if (maxPenetration > 0) this.comPosition.y += maxPenetration * 0.85;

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
    this.rootGroup.position.copy(this.comLocal).applyQuaternion(this.orientation).negate().add(this.comPosition);
  }

  _stepXPBDChain(chain, dt) {
    const nodes = chain.nodes, n = nodes.length;
    const invStiffness = 1 - chain.stiffness;
    const alpha = (0.0005 + invStiffness * 0.025) / Math.max(1e-5, dt * dt);
    const localGrav = new THREE.Vector3(0, this.gravity * 0.18 * invStiffness, 0)
      .applyQuaternion(this.orientation.clone().invert());

    for (let i = 1; i < n; i++) {
      const node = nodes[i];
      const vel = new THREE.Vector3().subVectors(node.pos, node.prev).multiplyScalar(0.92);
      node.prev.copy(node.pos);
      node.pos.add(vel).addScaledVector(localGrav, dt * dt);
      node.pos.lerp(node.rest, Math.min(1, dt * (2.5 + chain.stiffness * 10)));
    }

    const diff = new THREE.Vector3();
    for (let iter = 0; iter < 4; iter++) {
      for (let i = 0; i < n - 1; i++) {
        const a = nodes[i], b = nodes[i + 1], wSum = a.invMass + b.invMass;
        if (wSum <= 0) continue;
        diff.subVectors(b.pos, a.pos);
        const len = diff.length();
        if (len < 1e-6) continue;
        const corr = diff.multiplyScalar(-(len - chain.restLengths[i]) / ((wSum + alpha) * len));
        if (a.invMass > 0) a.pos.addScaledVector(corr, -a.invMass);
        if (b.invMass > 0) b.pos.addScaledVector(corr, b.invMass);
      }
    }

    const posAttr = chain.geometry.getAttribute('position');
    const restVerts = chain.restVerts;
    const d0 = new THREE.Vector3(), d1 = new THREE.Vector3(), delta = new THREE.Vector3();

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
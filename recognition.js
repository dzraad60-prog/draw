import * as THREE from 'three';

/**
 * RecognitionEngine (Stage 1 — Recognition & Shaping)
 * ----------------------------------------------------
 * Pure computational geometry engine (Zero external API):
 * Extracts 3D PCA principal drawing plane, separates outer silhouette strokes,
 * interior detail strokes (buttons/screens/eyes/patterns), and 3D out-of-plane
 * appendages, and produces a validated volumetric RecognitionBlueprint.
 */
export class RecognitionEngine {
  constructor() {
    this.stage = 1;
    this.stageName = 'Recognition & Shaping';
  }

  async process(input, context = {}) {
    const warnings = [];
    const errors = [];
    const onProgress = context.onProgress || (() => {});

    try {
      const { strokes, inflationStyle = 'auto' } = input || {};
      if (!Array.isArray(strokes) || strokes.length === 0) {
        errors.push('No drawing strokes supplied to RecognitionEngine.');
        return this._fail(errors, warnings);
      }

      onProgress(0.18, 'Stage 1/5 — Resampling 3D strokes & detecting loops...');
      const analyzed = this._preprocessStrokes(strokes);
      if (analyzed.length === 0) {
        errors.push('All strokes were degenerate (fewer than 2 distinct points).');
        return this._fail(errors, warnings);
      }

      onProgress(0.45, 'Stage 1/5 — Computing 3D PCA drawing plane & symmetry...');
      const allPts = analyzed.flatMap(s => s.resampled);
      const pca = this._computePCAFrame(allPts);
      const symmetry = this._detectBilateralSymmetry(allPts, pca);
      pca.symmetryScore = symmetry.score;
      pca.symmetryPlane = symmetry.plane;

      // Project all strokes onto (uAxis, vAxis, nAxis) around pca.origin
      this._projectStrokesToPlane(analyzed, pca);

      onProgress(0.75, 'Stage 1/5 — Separating silhouette, interior details & 3D parts...');
      const blueprint = this._buildBlueprintFromAnalysis(analyzed, pca, inflationStyle, warnings);

      const validation = this._validateBlueprint(blueprint);
      warnings.push(...validation.warnings);
      if (!validation.valid) {
        errors.push(...validation.errors);
        return this._fail(errors, warnings);
      }

      onProgress(1.0, 'Stage 1/5 — Structural analysis complete.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: blueprint,
        metrics: {
          strokeCount: analyzed.length,
          componentCount: blueprint.components.length,
          interiorDetailCount: blueprint.interiorStrokes.length,
          inflationMode: blueprint.inflationMode,
          planarity: Number(pca.planarity.toFixed(3)),
          symmetryScore: Number(pca.symmetryScore.toFixed(3))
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
  // 1. Stroke Resampling, Simplification & Corner Analysis
  // ---------------------------------------------------------------------------
  _preprocessStrokes(strokes) {
    const out = [];
    for (let idx = 0; idx < strokes.length; idx++) {
      const raw = strokes[idx];
      if (!raw.points || raw.points.length < 2) continue;

      const pts = raw.points
        .filter(p => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z))
        .map(p => new THREE.Vector3(p.x, p.y, p.z));
      if (pts.length < 2) continue;

      const length = this._polylineLength(pts);
      if (length < 0.012) continue;

      const resampled = this._resamplePolyline(pts, Math.min(72, Math.max(12, Math.ceil(length / 0.018))));
      const simplified = this._rdpSimplify3D(resampled, Math.max(0.005, (raw.radius || 0.016) * 0.45));

      const box = new THREE.Box3().setFromPoints(resampled);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const diag = size.length();

      const startEndDist = resampled[0].distanceTo(resampled[resampled.length - 1]);
      const closedLoop = startEndDist < Math.max(0.045, length * 0.17, diag * 0.24);
      const cornerSharpness = this._computeCornerSharpness(simplified);

      out.push({
        index: idx,
        id: raw.id || `stroke_${idx}`,
        color: raw.color || '#38bdf8',
        radius: Math.max(0.005, raw.radius || 0.016),
        length,
        closedLoop,
        cornerSharpness,
        center: { x: center.x, y: center.y, z: center.z },
        size: { x: size.x, y: size.y, z: size.z },
        resampled: resampled.map(v => ({ x: v.x, y: v.y, z: v.z })),
        simplified: simplified.map(v => ({ x: v.x, y: v.y, z: v.z })),
        uvPoints: [],
        wValues: [],
        uvBounds: null
      });
    }
    return out;
  }

  _polylineLength(pts) {
    let total = 0;
    for (let i = 1; i < pts.length; i++) total += pts[i].distanceTo(pts[i - 1]);
    return total;
  }

  _resamplePolyline(pts, targetCount) {
    const cum = [0];
    for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1] + pts[i].distanceTo(pts[i - 1]));
    const total = cum[cum.length - 1];
    if (total < 1e-6) return pts.slice(0, 2);

    const out = [];
    let seg = 0;
    for (let k = 0; k < targetCount; k++) {
      const d = (k / (targetCount - 1)) * total;
      while (seg < cum.length - 2 && cum[seg + 1] < d) seg++;
      const span = Math.max(1e-7, cum[seg + 1] - cum[seg]);
      const t = THREE.MathUtils.clamp((d - cum[seg]) / span, 0, 1);
      out.push(new THREE.Vector3().lerpVectors(pts[seg], pts[seg + 1], t));
    }
    return out;
  }

  _rdpSimplify3D(pts, epsilon) {
    if (pts.length <= 2) return pts.slice();
    const first = pts[0], last = pts[pts.length - 1];
    const line = new THREE.Line3(first, last);
    const closest = new THREE.Vector3();
    let maxDist = 0, index = -1;
    for (let i = 1; i < pts.length - 1; i++) {
      line.closestPointToPoint(pts[i], true, closest);
      const d = pts[i].distanceTo(closest);
      if (d > maxDist) { maxDist = d; index = i; }
    }
    if (maxDist > epsilon && index !== -1) {
      return this._rdpSimplify3D(pts.slice(0, index + 1), epsilon)
        .slice(0, -1)
        .concat(this._rdpSimplify3D(pts.slice(index), epsilon));
    }
    return [first, last];
  }

  _computeCornerSharpness(simplifiedPts) {
    if (simplifiedPts.length < 3) return 0;
    let sharpCount = 0;
    let totalAngles = 0;
    for (let i = 1; i < simplifiedPts.length - 1; i++) {
      const a = new THREE.Vector3().subVectors(simplifiedPts[i], simplifiedPts[i - 1]);
      const b = new THREE.Vector3().subVectors(simplifiedPts[i + 1], simplifiedPts[i]);
      if (a.lengthSq() < 1e-6 || b.lengthSq() < 1e-6) continue;
      a.normalize();
      b.normalize();
      const dot = THREE.MathUtils.clamp(a.dot(b), -1, 1);
      const angleDeg = THREE.MathUtils.radToDeg(Math.acos(dot));
      totalAngles++;
      if (angleDeg > 52 && angleDeg < 135) sharpCount++;
    }
    return totalAngles > 0 ? sharpCount / totalAngles : 0;
  }

  // ---------------------------------------------------------------------------
  // 2. 3D Jacobi PCA Drawing Plane Extraction
  // ---------------------------------------------------------------------------
  _computePCAFrame(points) {
    const n = points.length;
    const mean = { x: 0, y: 0, z: 0 };
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    for (const p of points) {
      mean.x += p.x; mean.y += p.y; mean.z += p.z;
      if (p.x < minX) minX = p.x; if (p.y < minY) minY = p.y; if (p.z < minZ) minZ = p.z;
      if (p.x > maxX) maxX = p.x; if (p.y > maxY) maxY = p.y; if (p.z > maxZ) maxZ = p.z;
    }
    mean.x /= n; mean.y /= n; mean.z /= n;

    let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
    for (const p of points) {
      const dx = p.x - mean.x, dy = p.y - mean.y, dz = p.z - mean.z;
      cxx += dx * dx; cxy += dx * dy; cxz += dx * dz;
      cyy += dy * dy; cyz += dy * dz; czz += dz * dz;
    }
    const invN = 1 / Math.max(1, n);
    const A = [
      [cxx * invN, cxy * invN, cxz * invN],
      [cxy * invN, cyy * invN, cyz * invN],
      [cxz * invN, cyz * invN, czz * invN]
    ];
    const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

    for (let iter = 0; iter < 24; iter++) {
      let p = 0, q = 1, maxOff = Math.abs(A[0][1]);
      if (Math.abs(A[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(A[0][2]); }
      if (Math.abs(A[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(A[1][2]); }
      if (maxOff < 1e-10) break;

      const app = A[p][p], aqq = A[q][q], apq = A[p][q];
      const tau = (aqq - app) / (2 * apq);
      const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1 / Math.sqrt(1 + t * t), s = t * c;

      A[p][p] = app - t * apq; A[q][q] = aqq + t * apq; A[p][q] = A[q][p] = 0;
      for (let r = 0; r < 3; r++) {
        if (r !== p && r !== q) {
          const arp = A[r][p], arq = A[r][q];
          A[r][p] = A[p][r] = c * arp - s * arq;
          A[r][q] = A[q][r] = s * arp + c * arq;
        }
        const vrp = V[r][p], vrq = V[r][q];
        V[r][p] = c * vrp - s * vrq; V[r][q] = s * vrp + c * vrq;
      }
    }

    const pairs = [
      { val: Math.max(0, A[0][0]), vec: new THREE.Vector3(V[0][0], V[1][0], V[2][0]).normalize() },
      { val: Math.max(0, A[1][1]), vec: new THREE.Vector3(V[0][1], V[1][1], V[2][1]).normalize() },
      { val: Math.max(0, A[2][2]), vec: new THREE.Vector3(V[0][2], V[1][2], V[2][2]).normalize() }
    ].sort((a, b) => b.val - a.val);

    const lambda1 = Math.max(1e-8, pairs[0].val);
    const lambda3 = Math.max(0, pairs[2].val);
    const planarity = THREE.MathUtils.clamp(1 - Math.sqrt(lambda3 / lambda1), 0, 1);

    // Build intuitive drawing plane basis: (uAxis = right, vAxis = up, nAxis = out-of-plane)
    const worldUp = new THREE.Vector3(0, 1, 0);
    let nAxis = pairs[2].vec.clone().normalize();
    // If drawing is nearly vertical plane, orient nAxis toward +Z (viewer)
    if (Math.abs(nAxis.y) < 0.5 && nAxis.z < 0) nAxis.negate();
    else if (Math.abs(nAxis.y) >= 0.5 && nAxis.y < 0) nAxis.negate();

    // Choose vAxis aligned as closely to worldUp as possible within the plane
    let vAxis = worldUp.clone().addScaledVector(nAxis, -worldUp.dot(nAxis));
    if (vAxis.lengthSq() < 1e-4) vAxis = pairs[1].vec.clone();
    else vAxis.normalize();

    let uAxis = new THREE.Vector3().crossVectors(vAxis, nAxis).normalize();
    if (uAxis.x < -0.2) {
      uAxis.negate();
      nAxis.negate();
    }

    const extX = Math.max(0.03, maxX - minX);
    const extY = Math.max(0.03, maxY - minY);
    const extZ = Math.max(0.03, maxZ - minZ);

    return {
      origin: { x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5, z: (minZ + maxZ) * 0.5 },
      centroid: mean,
      extents: { x: extX, y: extY, z: extZ },
      min: { x: minX, y: minY, z: minZ },
      max: { x: maxX, y: maxY, z: maxZ },
      diagonal: Math.hypot(extX, extY, extZ),
      uAxis: { x: uAxis.x, y: uAxis.y, z: uAxis.z },
      vAxis: { x: vAxis.x, y: vAxis.y, z: vAxis.z },
      nAxis: { x: nAxis.x, y: nAxis.y, z: nAxis.z },
      planarity,
      symmetryScore: 0,
      symmetryPlane: { point: mean, normal: { x: uAxis.x, y: uAxis.y, z: uAxis.z } }
    };
  }

  _detectBilateralSymmetry(points, pca) {
    if (points.length < 8) {
      return { score: 0, plane: { point: pca.origin, normal: pca.uAxis } };
    }
    const stride = Math.max(1, Math.floor(points.length / 160));
    const sample = [];
    for (let i = 0; i < points.length; i += stride) {
      sample.push(new THREE.Vector3(points[i].x, points[i].y, points[i].z));
    }

    const normal = new THREE.Vector3(pca.uAxis.x, pca.uAxis.y, pca.uAxis.z).normalize();
    const origin = new THREE.Vector3(pca.origin.x, pca.origin.y, pca.origin.z);
    let sumMinDist = 0;
    const reflected = new THREE.Vector3();
    const delta = new THREE.Vector3();

    for (const p of sample) {
      delta.subVectors(p, origin);
      const signed = delta.dot(normal);
      reflected.copy(p).addScaledVector(normal, -2 * signed);
      let minD2 = Infinity;
      for (const q of sample) {
        const d2 = reflected.distanceToSquared(q);
        if (d2 < minD2) minD2 = d2;
      }
      sumMinDist += Math.sqrt(minD2);
    }

    const avgError = sumMinDist / sample.length;
    const score = THREE.MathUtils.clamp(1 - (avgError / Math.max(0.05, pca.diagonal)) * 4.5, 0, 1);
    return {
      score,
      plane: { point: { ...pca.origin }, normal: { x: normal.x, y: normal.y, z: normal.z } }
    };
  }

  // ---------------------------------------------------------------------------
  // 3. Project Strokes onto Drawing Plane & Separate Silhouette vs Details
  // ---------------------------------------------------------------------------
  _projectStrokesToPlane(strokes, pca) {
    const origin = new THREE.Vector3(pca.origin.x, pca.origin.y, pca.origin.z);
    const uA = new THREE.Vector3(pca.uAxis.x, pca.uAxis.y, pca.uAxis.z);
    const vA = new THREE.Vector3(pca.vAxis.x, pca.vAxis.y, pca.vAxis.z);
    const nA = new THREE.Vector3(pca.nAxis.x, pca.nAxis.y, pca.nAxis.z);

    let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
    const delta = new THREE.Vector3();

    for (const s of strokes) {
      s.planeCoords = [];
      let suMin = Infinity, suMax = -Infinity, svMin = Infinity, svMax = -Infinity;
      let swAbsSum = 0;

      for (const pt of s.resampled) {
        delta.set(pt.x - origin.x, pt.y - origin.y, pt.z - origin.z);
        const u = delta.dot(uA);
        const v = delta.dot(vA);
        const w = delta.dot(nA);
        s.planeCoords.push({ u, v, w });
        swAbsSum += Math.abs(w);

        if (u < suMin) suMin = u; if (u > suMax) suMax = u;
        if (v < svMin) svMin = v; if (v > svMax) svMax = v;
        if (u < uMin) uMin = u; if (u > uMax) uMax = u;
        if (v < vMin) vMin = v; if (v > vMax) vMax = v;
      }

      s.planeBounds = {
        uMin: suMin, uMax: suMax, vMin: svMin, vMax: svMax,
        uSpan: Math.max(0.01, suMax - suMin),
        vSpan: Math.max(0.01, svMax - svMin),
        area: Math.max(0.0001, (suMax - suMin) * (svMax - svMin)),
        meanAbsW: swAbsSum / Math.max(1, s.planeCoords.length)
      };
    }

    const spanU = Math.max(0.05, uMax - uMin);
    const spanV = Math.max(0.05, vMax - vMin);
    const maxSpan = Math.max(spanU, spanV);

    // Uniform aspect-preserving normalization into [0.1, 0.9]^2
    const pad = 0.1;
    const scale = (1 - 2 * pad) / maxSpan;
    const uOffset = 0.5 - ((uMin + uMax) * 0.5) * scale;
    const vOffset = 0.5 - ((vMin + vMax) * 0.5) * scale;

    pca.planeSpan = { uMin, uMax, vMin, vMax, spanU, spanV, maxSpan, scale, uOffset, vOffset };

    for (const s of strokes) {
      s.uvPoints = s.planeCoords.map(c => ({
        u: THREE.MathUtils.clamp(c.u * scale + uOffset, 0.02, 0.98),
        v: THREE.MathUtils.clamp(c.v * scale + vOffset, 0.02, 0.98),
        w: c.w
      }));
    }
  }

  _buildBlueprintFromAnalysis(strokes, pca, inflationStyle, warnings) {
    const maxSpan = pca.planeSpan.maxSpan;
    const byAreaDesc = strokes.slice().sort((a, b) => b.planeBounds.area - a.planeBounds.area);
    const largest = byAreaDesc[0];

    // Determine whether the drawing has a primary closed/large silhouette suitable for EDT Inflation
    const hasClosedMain = largest.closedLoop || (strokes.length > 1 && largest.planeBounds.area > (pca.planeSpan.spanU * pca.planeSpan.spanV) * 0.35);

    const silhouetteStrokes = [];
    const interiorStrokes = [];
    const appendageStrokes = [];

    if (hasClosedMain) {
      silhouetteStrokes.push(largest);

      const lb = largest.planeBounds;
      const margin = maxSpan * 0.045;
      const outOfPlaneThreshold = Math.max(0.055, maxSpan * 0.16);

      for (let i = 1; i < byAreaDesc.length; i++) {
        const s = byAreaDesc[i];
        const sb = s.planeBounds;

        // Check if stroke extends prominently out of the drawing plane (3D appendage)
        if (s.planeBounds.meanAbsW > outOfPlaneThreshold) {
          appendageStrokes.push(s);
          continue;
        }

        // Check if stroke lies inside (or mostly inside) the primary silhouette bounds
        const insideU = sb.uMin >= lb.uMin - margin && sb.uMax <= lb.uMax + margin;
        const insideV = sb.vMin >= lb.vMin - margin && sb.vMax <= lb.vMax + margin;
        const smallerThanMain = sb.area < lb.area * 0.72;

        if (insideU && insideV && smallerThanMain) {
          interiorStrokes.push(s);
        } else {
          // Part of outer multi-stroke boundary or attached co-planar limb
          silhouetteStrokes.push(s);
        }
      }
    } else if (strokes.length === 1) {
      // Single open stroke (e.g., curved banana, horn, stem, wave)
      silhouetteStrokes.push(largest);
    } else {
      // Multiple overlapping open strokes -> check if they form a multi-stroke closed shell or 3D parts
      for (const s of strokes) {
        if (s.planeBounds.meanAbsW > Math.max(0.055, maxSpan * 0.18)) {
          appendageStrokes.push(s);
        } else {
          silhouetteStrokes.push(s);
        }
      }
      if (silhouetteStrokes.length === 0) silhouetteStrokes.push(...appendageStrokes.splice(0, 1));
    }

    // Decide inflation style (hard_bevel vs organic_dome)
    let resolvedStyle = inflationStyle;
    if (resolvedStyle === 'auto') {
      const avgSharp = silhouetteStrokes.reduce((acc, s) => acc + s.cornerSharpness, 0) / silhouetteStrokes.length;
      resolvedStyle = avgSharp > 0.36 ? 'hard_bevel' : 'organic_dome';
    }

    const components = [];

    // Primary Component
    const mainPts = silhouetteStrokes.flatMap(s => s.resampled);
    const mainBox = new THREE.Box3().setFromPoints(mainPts.map(p => new THREE.Vector3(p.x, p.y, p.z)));
    const mainCenter = mainBox.getCenter(new THREE.Vector3());
    const mainSize = mainBox.getSize(new THREE.Vector3());

    const isSingleOpenTube = !hasClosedMain && silhouetteStrokes.length === 1 && !largest.closedLoop;
    const targetDepth = Math.max(0.04, maxSpan * (resolvedStyle === 'hard_bevel' ? 0.24 : 0.32));

    if (mainSize.z < targetDepth * 0.65 && pca.planarity > 0.65) {
      mainSize.z = targetDepth;
    }

    const mainSpine = isSingleOpenTube
      ? this._resamplePolyline(largest.resampled.map(p => new THREE.Vector3(p.x, p.y, p.z)), 9).map(v => ({ x: v.x, y: v.y, z: v.z }))
      : this._defaultSpineForBounds(mainCenter, mainSize);

    const baseR = isSingleOpenTube
      ? Math.max(largest.radius * 1.85, maxSpan * 0.085)
      : Math.max(0.03, Math.min(mainSize.x, mainSize.y) * 0.38);

    const mainRadii = mainSpine.map((_, k) => {
      const t = mainSpine.length > 1 ? k / (mainSpine.length - 1) : 0.5;
      return isSingleOpenTube
        ? Math.max(0.008, baseR * (0.45 + 0.72 * Math.sin(t * Math.PI)))
        : baseR;
    });

    components.push({
      id: 'main_body',
      name: isSingleOpenTube ? 'curved_sculpt' : 'main_silhouette',
      role: 'core',
      generatorHint: isSingleOpenTube ? 'rmf_loft' : 'edt_inflate',
      inflationMode: resolvedStyle,
      bounds: {
        center: { x: mainCenter.x, y: mainCenter.y, z: mainCenter.z },
        size: { x: Math.max(0.03, mainSize.x), y: Math.max(0.03, mainSize.y), z: Math.max(0.03, mainSize.z) }
      },
      spinePoints: mainSpine,
      profileRadii: mainRadii,
      superellipseExp: resolvedStyle === 'hard_bevel' ? 4.5 : 2.0,
      strokeIds: silhouetteStrokes.map(s => s.id),
      strokes: silhouetteStrokes,
      color: largest.color,
      materialHint: resolvedStyle === 'hard_bevel' ? 'painted_metal' : 'organic_skin',
      flexibility: isSingleOpenTube ? 0.25 : 0.0,
      closedLoop: hasClosedMain
    });

    // Out-of-plane 3D Appendages
    appendageStrokes.forEach((s, idx) => {
      const spine = this._resamplePolyline(s.resampled.map(p => new THREE.Vector3(p.x, p.y, p.z)), 8)
        .map(v => ({ x: v.x, y: v.y, z: v.z }));
      const rBase = Math.max(s.radius * 1.45, 0.016);
      const radii = spine.map((_, k) => {
        const t = k / Math.max(1, spine.length - 1);
        return Math.max(0.007, rBase * (1.0 - 0.35 * t));
      });

      components.push({
        id: `appendage_${idx}`,
        name: `limb_3d_${idx}`,
        role: s.closedLoop ? 'wheel' : 'limb',
        generatorHint: s.closedLoop ? 'lathe_revolve' : 'rmf_loft',
        inflationMode: resolvedStyle,
        bounds: { center: { ...s.center }, size: { x: Math.max(0.025, s.size.x), y: Math.max(0.025, s.size.y), z: Math.max(0.025, s.size.z) } },
        spinePoints: spine,
        profileRadii: radii,
        superellipseExp: 2.0,
        strokeIds: [s.id],
        strokes: [s],
        color: s.color,
        materialHint: resolvedStyle === 'hard_bevel' ? 'painted_metal' : 'organic_skin',
        flexibility: s.closedLoop ? 0.0 : 0.35,
        closedLoop: s.closedLoop
      });
    });

    if (interiorStrokes.length > 0) {
      warnings.push(`Preserved ${interiorStrokes.length} interior detail stroke(s) for crisp UV texture & relief projection.`);
    }

    const category = appendageStrokes.length >= 2
      ? (resolvedStyle === 'hard_bevel' ? 'machine' : 'character')
      : 'static';

    return {
      label: isSingleOpenTube ? '3D Curved Form' : (interiorStrokes.length > 0 ? 'Detailed 3D Object' : 'Inflated 3D Form'),
      category,
      inflationMode: resolvedStyle,
      principalAxes: pca,
      components,
      interiorStrokes,
      connections: components.slice(1).map(c => ({
        parentId: 'main_body',
        childId: c.id,
        jointType: c.role === 'wheel' ? 'wheel_axle' : 'ball',
        anchorWorld: { ...mainCenter }
      }))
    };
  }

  _defaultSpineForBounds(center, size) {
    if (size.y >= size.x) {
      return [
        { x: center.x, y: center.y - size.y * 0.4, z: center.z },
        { x: center.x, y: center.y, z: center.z },
        { x: center.x, y: center.y + size.y * 0.4, z: center.z }
      ];
    }
    return [
      { x: center.x - size.x * 0.4, y: center.y, z: center.z },
      { x: center.x, y: center.y, z: center.z },
      { x: center.x + size.x * 0.4, y: center.y, z: center.z }
    ];
  }

  _validateBlueprint(bp) {
    const errors = [], warnings = [];
    if (!bp || !Array.isArray(bp.components) || bp.components.length === 0) {
      errors.push('Blueprint contains zero components.');
      return { valid: false, errors, warnings };
    }
    for (const c of bp.components) {
      if (!c.bounds?.center || !c.bounds?.size || !Array.isArray(c.spinePoints) || c.spinePoints.length < 2) {
        errors.push(`Component "${c.name}" has invalid bounds or spine.`);
      }
    }
    return { valid: errors.length === 0, errors, warnings };
  }
}
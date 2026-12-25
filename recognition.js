import * as THREE from 'three';

/**
 * RecognitionEngine (Stage 1 — Recognition & Shaping)
 * ----------------------------------------------------
 * Analyzes raw 3D VR air-drawing strokes geometrically and semantically
 * (via Gemini 4 Live multimodal tool calling) to produce a validated
 * volumetric RecognitionBlueprint for Stage 2 reconstruction.
 */
export class RecognitionEngine {
  constructor() {
    this.stage = 1;
    this.stageName = 'Recognition & Shaping';
  }

  /**
   * Gemini 4 Live Function Declaration for Stage 1.
   */
  getToolDeclaration() {
    return {
      name: 'submit_recognition_blueprint',
      description:
        'Submit a complete 3D semantic and volumetric decomposition of the user air-drawing. ' +
        'Identify arbitrary objects (animals, characters, furniture, vehicles, machines, or unfamiliar creations), ' +
        'estimate missing 3D depth/volume, detect overlapping or symmetric components, and assign reconstruction strategies.',
      parameters: {
        type: 'OBJECT',
        properties: {
          label: {
            type: 'STRING',
            description: 'Specific descriptive name of the drawn object (e.g., "Dragon", "Sports Car", "Desk Lamp", "Alien Mech").'
          },
          category: {
            type: 'STRING',
            enum: ['animal', 'character', 'machine', 'vehicle', 'static'],
            description: 'Top-level functional category determining physics and rigging behavior.'
          },
          confidence: {
            type: 'NUMBER',
            description: 'Confidence score between 0.0 and 1.0.'
          },
          description: {
            type: 'STRING',
            description: 'Concise structural description explaining proportions, depth estimation, and overlapping components.'
          },
          estimatedDepthRatio: {
            type: 'NUMBER',
            description: 'Estimated Z-depth relative to major width/height (0.15 to 1.5) if the drawing appears flat.'
          },
          bilateralSymmetry: {
            type: 'BOOLEAN',
            description: 'True if left/right mirror symmetry applies to the object.'
          },
          components: {
            type: 'ARRAY',
            description: 'List of 3D structural components forming the complete object.',
            items: {
              type: 'OBJECT',
              properties: {
                id: { type: 'STRING' },
                name: { type: 'STRING', description: 'Anatomical or mechanical part name (e.g., torso, head, wing_L, wheel_FL, chassis).' },
                role: {
                  type: 'STRING',
                  enum: ['core', 'head', 'limb', 'appendage', 'wheel', 'wing', 'tail', 'prop', 'shell', 'detail'],
                  description: 'Structural role of this part.'
                },
                generatorHint: {
                  type: 'STRING',
                  enum: ['sdf_marching_cubes', 'rmf_loft', 'lathe_revolve', 'bevel_extrude'],
                  description: 'Best 3D geometry generator for this part.'
                },
                blendGroup: {
                  type: 'STRING',
                  description: 'Components sharing the same non-empty blendGroup fuse smoothly via SDF smooth-min (e.g., "organic_body").'
                },
                matchedStrokeIndices: {
                  type: 'ARRAY',
                  items: { type: 'NUMBER' },
                  description: 'Indices from the provided stroke/cluster summary corresponding to this component. Empty if inferred/completed.'
                },
                centerWorld: {
                  type: 'ARRAY',
                  items: { type: 'NUMBER' },
                  description: '3D [x, y, z] center in world meters.'
                },
                sizeWorld: {
                  type: 'ARRAY',
                  items: { type: 'NUMBER' },
                  description: '3D [width, height, depth] extents in meters.'
                },
                spinePoints: {
                  type: 'ARRAY',
                  description: 'Ordered 3D centerline points [[x,y,z], ...] along this component.',
                  items: {
                    type: 'ARRAY',
                    items: { type: 'NUMBER' }
                  }
                },
                profileRadii: {
                  type: 'ARRAY',
                  items: { type: 'NUMBER' },
                  description: 'Cross-sectional radius in meters corresponding to spinePoints.'
                },
                superellipseExp: {
                  type: 'NUMBER',
                  description: 'Cross-section shape factor: 2.0 for circular/organic, 3.5-6.0 for rounded-box/mechanical.'
                },
                symmetryMirror: {
                  type: 'BOOLEAN',
                  description: 'If true and only one side was drawn, mirror across the symmetry plane.'
                },
                materialHint: {
                  type: 'STRING',
                  description: 'Material appearance (e.g., "scales", "fur", "skin", "painted_metal", "brushed_steel", "wood", "ceramic", "glass", "rubber").'
                },
                flexibility: {
                  type: 'NUMBER',
                  description: '0.0 (rigid) to 1.0 (soft/flexible like tail, tentacle, antenna, cloth).'
                }
              },
              required: ['id', 'name', 'role', 'generatorHint', 'centerWorld', 'sizeWorld']
            }
          },
          connections: {
            type: 'ARRAY',
            description: 'Structural joints or attachment points between components.',
            items: {
              type: 'OBJECT',
              properties: {
                parentId: { type: 'STRING' },
                childId: { type: 'STRING' },
                jointType: {
                  type: 'STRING',
                  enum: ['fused', 'ball', 'hinge', 'wheel_axle', 'fixed']
                },
                anchorWorld: {
                  type: 'ARRAY',
                  items: { type: 'NUMBER' }
                }
              },
              required: ['parentId', 'childId', 'jointType']
            }
          }
        },
        required: ['label', 'category', 'confidence', 'description', 'components']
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
      const { strokes, views = [], aiClient = null, mode = 'gemini4-live' } = input || {};
      if (!Array.isArray(strokes) || strokes.length === 0) {
        errors.push('No drawing strokes supplied to RecognitionEngine.');
        return this._fail(errors, warnings);
      }

      onProgress(0.15, 'Stage 1/5 — Resampling & extracting 3D stroke topology...');
      const analyzedStrokes = this._preprocessStrokes(strokes);
      if (analyzedStrokes.length === 0) {
        errors.push('All strokes were degenerate (fewer than 2 distinct points).');
        return this._fail(errors, warnings);
      }

      onProgress(0.32, 'Stage 1/5 — Computing 3D PCA orientation & bilateral symmetry...');
      const allPoints = analyzedStrokes.flatMap(s => s.resampled);
      const principalAxes = this._computePCAAndBounds(allPoints);
      const symmetry = this._detectBilateralSymmetry(allPoints, principalAxes);
      principalAxes.symmetryScore = symmetry.score;
      principalAxes.symmetryPlane = symmetry.plane;

      onProgress(0.48, 'Stage 1/5 — Clustering overlapping parts & extracting junctions...');
      const clusters = this._clusterStrokes(analyzedStrokes, principalAxes);

      let blueprint;

      if (mode === 'gemini4-live') {
        if (!aiClient) {
          errors.push('Gemini 4 Live client is required in gemini4-live mode.');
          return this._fail(errors, warnings);
        }
        onProgress(0.62, 'Stage 1/5 — Querying Gemini 4 Live for semantic 3D interpretation...');
        const aiResult = await this._queryGeminiRecognition(
          aiClient,
          analyzedStrokes,
          clusters,
          principalAxes,
          views
        );
        blueprint = this._reconcileAIBlueprint(
          aiResult.args,
          analyzedStrokes,
          clusters,
          principalAxes,
          warnings
        );
      } else {
        onProgress(0.65, 'Stage 1/5 — Building geometric volumetric blueprint (Local Mode)...');
        blueprint = this._buildLocalGeometricBlueprint(
          analyzedStrokes,
          clusters,
          principalAxes,
          warnings
        );
      }

      onProgress(0.85, 'Stage 1/5 — Completing missing depth & validating blueprint...');
      this._completeMissingDepthAndMirrors(blueprint, principalAxes, warnings);
      const validation = this._validateBlueprint(blueprint);
      warnings.push(...validation.warnings);

      if (!validation.valid) {
        errors.push(...validation.errors);
        return this._fail(errors, warnings);
      }

      onProgress(1.0, 'Stage 1/5 — Recognition & shaping validated.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: blueprint,
        metrics: {
          strokeCount: analyzedStrokes.length,
          clusterCount: clusters.length,
          componentCount: blueprint.components.length,
          planarity: Number(principalAxes.planarity.toFixed(3)),
          symmetryScore: Number(principalAxes.symmetryScore.toFixed(3)),
          category: blueprint.category,
          confidence: blueprint.confidence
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
  // 1. Stroke Resampling, Simplification & Topological Feature Extraction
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
      if (length < 0.015) continue;

      const resampled = this._resamplePolyline(pts, Math.min(48, Math.max(10, Math.ceil(length / 0.025))));
      const simplified = this._rdpSimplify3D(resampled, Math.max(0.004, (raw.radius || 0.018) * 0.35));

      const box = new THREE.Box3().setFromPoints(resampled);
      const center = box.getCenter(new THREE.Vector3());
      const size = box.getSize(new THREE.Vector3());
      const diag = size.length();

      const startEndDist = resampled[0].distanceTo(resampled[resampled.length - 1]);
      const closedLoop = startEndDist < Math.max(0.04, length * 0.16, diag * 0.22);

      const strokePca = this._computePCAAndBounds(resampled);

      out.push({
        index: idx,
        id: raw.id || `stroke_${idx}`,
        color: raw.color || '#4cc9f0',
        radius: Math.max(0.005, raw.radius || 0.018),
        length,
        closedLoop,
        planarity: strokePca.planarity,
        box,
        center: { x: center.x, y: center.y, z: center.z },
        size: { x: size.x, y: size.y, z: size.z },
        resampled: resampled.map(v => ({ x: v.x, y: v.y, z: v.z })),
        simplified: simplified.map(v => ({ x: v.x, y: v.y, z: v.z })),
        pca: strokePca
      });
    }
    return out;
  }

  _polylineLength(pts) {
    let total = 0;
    for (let i = 1; i < pts.length; i++) {
      total += pts[i].distanceTo(pts[i - 1]);
    }
    return total;
  }

  _resamplePolyline(pts, targetCount) {
    const cum = [0];
    for (let i = 1; i < pts.length; i++) {
      cum.push(cum[i - 1] + pts[i].distanceTo(pts[i - 1]));
    }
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
    const first = pts[0];
    const last = pts[pts.length - 1];
    const line = new THREE.Line3(first, last);
    const closest = new THREE.Vector3();

    let maxDist = 0;
    let index = -1;
    for (let i = 1; i < pts.length - 1; i++) {
      line.closestPointToPoint(pts[i], true, closest);
      const d = pts[i].distanceTo(closest);
      if (d > maxDist) {
        maxDist = d;
        index = i;
      }
    }

    if (maxDist > epsilon && index !== -1) {
      const left = this._rdpSimplify3D(pts.slice(0, index + 1), epsilon);
      const right = this._rdpSimplify3D(pts.slice(index), epsilon);
      return left.slice(0, -1).concat(right);
    }
    return [first, last];
  }

  // ---------------------------------------------------------------------------
  // 2. Exact 3x3 Symmetric Jacobi Eigenvalue PCA + Bounds
  // ---------------------------------------------------------------------------
  _computePCAAndBounds(points) {
    const n = points.length;
    const mean = { x: 0, y: 0, z: 0 };
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

    for (const p of points) {
      mean.x += p.x;
      mean.y += p.y;
      mean.z += p.z;
      if (p.x < minX) minX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.z < minZ) minZ = p.z;
      if (p.x > maxX) maxX = p.x;
      if (p.y > maxY) maxY = p.y;
      if (p.z > maxZ) maxZ = p.z;
    }
    mean.x /= n;
    mean.y /= n;
    mean.z /= n;

    // 3x3 Covariance Matrix
    let cxx = 0, cxy = 0, cxz = 0, cyy = 0, cyz = 0, czz = 0;
    for (const p of points) {
      const dx = p.x - mean.x;
      const dy = p.y - mean.y;
      const dz = p.z - mean.z;
      cxx += dx * dx;
      cxy += dx * dy;
      cxz += dx * dz;
      cyy += dy * dy;
      cyz += dy * dz;
      czz += dz * dz;
    }
    const invN = 1 / Math.max(1, n);
    const A = [
      [cxx * invN, cxy * invN, cxz * invN],
      [cxy * invN, cyy * invN, cyz * invN],
      [cxz * invN, cyz * invN, czz * invN]
    ];
    const V = [
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1]
    ];

    // Jacobi rotations for 3x3 symmetric matrix
    for (let iter = 0; iter < 24; iter++) {
      let p = 0, q = 1, maxOff = Math.abs(A[0][1]);
      if (Math.abs(A[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(A[0][2]); }
      if (Math.abs(A[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(A[1][2]); }
      if (maxOff < 1e-10) break;

      const app = A[p][p];
      const aqq = A[q][q];
      const apq = A[p][q];
      const tau = (aqq - app) / (2 * apq);
      const t = tau >= 0
        ? 1 / (tau + Math.sqrt(1 + tau * tau))
        : -1 / (-tau + Math.sqrt(1 + tau * tau));
      const c = 1 / Math.sqrt(1 + t * t);
      const s = t * c;

      A[p][p] = app - t * apq;
      A[q][q] = aqq + t * apq;
      A[p][q] = A[q][p] = 0;

      for (let r = 0; r < 3; r++) {
        if (r !== p && r !== q) {
          const arp = A[r][p];
          const arq = A[r][q];
          A[r][p] = A[p][r] = c * arp - s * arq;
          A[r][q] = A[q][r] = s * arp + c * arq;
        }
        const vrp = V[r][p];
        const vrq = V[r][q];
        V[r][p] = c * vrp - s * vrq;
        V[r][q] = s * vrp + c * vrq;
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

    const extX = Math.max(0.03, maxX - minX);
    const extY = Math.max(0.03, maxY - minY);
    const extZ = Math.max(0.03, maxZ - minZ);

    // Orient right/up/forward meaningfully with world Y preference
    const up = new THREE.Vector3(0, 1, 0);
    const right = pairs[0].vec.clone();
    if (Math.abs(right.dot(up)) > 0.85) {
      right.copy(pairs[1].vec);
    }
    if (right.x < 0) right.negate();
    const forward = new THREE.Vector3().crossVectors(right, up).normalize();
    const orthoUp = new THREE.Vector3().crossVectors(forward, right).normalize();

    return {
      origin: { x: (minX + maxX) * 0.5, y: (minY + maxY) * 0.5, z: (minZ + maxZ) * 0.5 },
      centroid: mean,
      extents: { x: extX, y: extY, z: extZ },
      min: { x: minX, y: minY, z: minZ },
      max: { x: maxX, y: maxY, z: maxZ },
      diagonal: Math.hypot(extX, extY, extZ),
      right: { x: right.x, y: right.y, z: right.z },
      up: { x: orthoUp.x, y: orthoUp.y, z: orthoUp.z },
      forward: { x: forward.x, y: forward.y, z: forward.z },
      eigenvalues: [pairs[0].val, pairs[1].val, pairs[2].val],
      planarity,
      symmetryScore: 0,
      symmetryPlane: { point: mean, normal: { x: 1, y: 0, z: 0 } }
    };
  }

  // ---------------------------------------------------------------------------
  // 3. Bilateral Symmetry Detection
  // ---------------------------------------------------------------------------
  _detectBilateralSymmetry(points, pca) {
    if (points.length < 8) {
      return { score: 0, plane: { point: pca.origin, normal: { x: 1, y: 0, z: 0 } } };
    }
    const stride = Math.max(1, Math.floor(points.length / 180));
    const sample = [];
    for (let i = 0; i < points.length; i += stride) {
      sample.push(new THREE.Vector3(points[i].x, points[i].y, points[i].z));
    }

    const candidates = [
      new THREE.Vector3(1, 0, 0),
      new THREE.Vector3(pca.right.x, pca.right.y, pca.right.z).normalize(),
      new THREE.Vector3(pca.forward.x, pca.forward.y, pca.forward.z).normalize()
    ];

    const origin = new THREE.Vector3(pca.origin.x, pca.origin.y, pca.origin.z);
    let bestScore = 0;
    let bestNormal = candidates[0];

    for (const normal of candidates) {
      let sumMinDist = 0;
      const reflected = new THREE.Vector3();
      const delta = new THREE.Vector3();

      for (const p of sample) {
        delta.subVectors(p, origin);
        const signed = delta.dot(normal);
        reflected.copy(p).addScaledVector(normal, -2 * signed);

        let minDistSq = Infinity;
        for (const q of sample) {
          const dSq = reflected.distanceToSquared(q);
          if (dSq < minDistSq) minDistSq = dSq;
        }
        sumMinDist += Math.sqrt(minDistSq);
      }

      const avgError = sumMinDist / sample.length;
      const normError = avgError / Math.max(0.05, pca.diagonal);
      const score = THREE.MathUtils.clamp(1 - normError * 4.5, 0, 1);
      if (score > bestScore) {
        bestScore = score;
        bestNormal = normal.clone();
      }
    }

    return {
      score: bestScore,
      plane: {
        point: { ...pca.origin },
        normal: { x: bestNormal.x, y: bestNormal.y, z: bestNormal.z }
      }
    };
  }

  // ---------------------------------------------------------------------------
  // 4. Spatial Proximity Clustering & Overlap/Junction Detection
  // ---------------------------------------------------------------------------
  _clusterStrokes(strokes, pca) {
    const n = strokes.length;
    const parent = Array.from({ length: n }, (_, i) => i);
    const find = (i) => (parent[i] === i ? i : (parent[i] = find(parent[i])));
    const union = (a, b) => {
      const ra = find(a), rb = find(b);
      if (ra !== rb) parent[rb] = ra;
    };

    const mergeTol = Math.max(0.035, pca.diagonal * 0.055);
    const overlaps = [];

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const res = this._closestPointsBetweenStrokes(strokes[i], strokes[j]);
        const threshold = Math.max(mergeTol, (strokes[i].radius + strokes[j].radius) * 1.9);
        if (res.distance <= threshold) {
          overlaps.push({
            strokeA: strokes[i].index,
            strokeB: strokes[j].index,
            distance: res.distance,
            anchor: res.midpoint
          });
          // Merge strokes that strongly interweave or share similar spatial scale
          const sameScale =
            Math.max(strokes[i].length, strokes[j].length) /
              Math.max(0.02, Math.min(strokes[i].length, strokes[j].length)) < 2.2;
          const overlapCount = this._countClosePoints(strokes[i], strokes[j], threshold * 1.15);
          if (overlapCount >= 3 && sameScale) {
            union(i, j);
          }
        }
      }
    }

    const groups = new Map();
    for (let i = 0; i < n; i++) {
      const r = find(i);
      if (!groups.has(r)) groups.set(r, []);
      groups.get(r).push(strokes[i]);
    }

    const clusters = [];
    let cid = 0;
    for (const memberStrokes of groups.values()) {
      const pts = memberStrokes.flatMap(s => s.resampled);
      const cpca = this._computePCAAndBounds(pts);
      const avgRadius = memberStrokes.reduce((acc, s) => acc + s.radius, 0) / memberStrokes.length;
      const dominantColor = memberStrokes[0].color;
      const anyClosed = memberStrokes.some(s => s.closedLoop);

      clusters.push({
        clusterId: cid++,
        strokeIndices: memberStrokes.map(s => s.index),
        strokeIds: memberStrokes.map(s => s.id),
        strokes: memberStrokes,
        bounds: {
          center: cpca.origin,
          size: cpca.extents,
          min: cpca.min,
          max: cpca.max
        },
        pca: cpca,
        avgRadius,
        dominantColor,
        closedLoop: anyClosed,
        overlaps: overlaps.filter(
          o => memberStrokes.some(s => s.index === o.strokeA || s.index === o.strokeB)
        )
      });
    }

    return clusters;
  }

  _closestPointsBetweenStrokes(a, b) {
    let minD2 = Infinity;
    let bestA = a.resampled[0];
    let bestB = b.resampled[0];
    for (let i = 0; i < a.resampled.length; i += 2) {
      const pa = a.resampled[i];
      for (let j = 0; j < b.resampled.length; j += 2) {
        const pb = b.resampled[j];
        const d2 = (pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2 + (pa.z - pb.z) ** 2;
        if (d2 < minD2) {
          minD2 = d2;
          bestA = pa;
          bestB = pb;
        }
      }
    }
    return {
      distance: Math.sqrt(minD2),
      midpoint: {
        x: (bestA.x + bestB.x) * 0.5,
        y: (bestA.y + bestB.y) * 0.5,
        z: (bestA.z + bestB.z) * 0.5
      }
    };
  }

  _countClosePoints(a, b, tol) {
    const tol2 = tol * tol;
    let count = 0;
    for (let i = 0; i < a.resampled.length; i += 2) {
      const pa = a.resampled[i];
      for (let j = 0; j < b.resampled.length; j += 2) {
        const pb = b.resampled[j];
        const d2 = (pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2 + (pa.z - pb.z) ** 2;
        if (d2 <= tol2) {
          count++;
          break;
        }
      }
    }
    return count;
  }

  // ---------------------------------------------------------------------------
  // 5. Gemini 4 Live Query & Grounded Reconciliation
  // ---------------------------------------------------------------------------
  async _queryGeminiRecognition(aiClient, strokes, clusters, pca, views) {
    const imageParts = views.map(v => ({
      inlineData: { mimeType: v.mimeType || 'image/png', data: v.base64 }
    }));

    const strokeSummary = strokes.map(s => ({
      strokeIndex: s.index,
      color: s.color,
      radius: Number(s.radius.toFixed(4)),
      length: Number(s.length.toFixed(3)),
      closedLoop: s.closedLoop,
      center: this._roundVec(s.center),
      size: this._roundVec(s.size),
      simplifiedPoints: s.simplified.slice(0, 14).map(p => this._roundVecArray(p))
    }));

    const clusterSummary = clusters.map(c => ({
      clusterId: c.clusterId,
      strokeIndices: c.strokeIndices,
      center: this._roundVec(c.bounds.center),
      size: this._roundVec(c.bounds.size),
      closedLoop: c.closedLoop
    }));

    const prompt = [
      'STAGE 1 — RECOGNITION & 3D SHAPING.',
      'Analyze the 4 rendered angles (front, right_side, top, iso_three_quarter) AND the exact 3D stroke telemetry below.',
      `Global Bounding Center: ${JSON.stringify(this._roundVec(pca.origin))}`,
      `Global Extents (W,H,D): ${JSON.stringify(this._roundVec(pca.extents))}`,
      `Planarity (0=3D volumetric, 1=flat): ${pca.planarity.toFixed(3)}`,
      `Detected Bilateral Symmetry Score: ${pca.symmetryScore.toFixed(3)}`,
      `Stroke Clusters (${clusters.length}): ${JSON.stringify(clusterSummary)}`,
      `Strokes (${strokes.length}): ${JSON.stringify(strokeSummary)}`,
      '',
      'INSTRUCTIONS:',
      '1. Identify what object the user drew (any category: animal, character, machine, vehicle, furniture, or unfamiliar object).',
      '2. Decompose it into coherent 3D structural components in the EXACT world coordinate frame above.',
      '3. If the drawing is flat (planarity > 0.75) or missing back/depth/symmetric limbs, complete the missing 3D volume, depth thickness, and mirror parts.',
      '4. Assign matchedStrokeIndices accurately, provide spinePoints and profileRadii for swept/organic parts, and specify blendGroup for organic parts that should fuse smoothly.',
      '5. Call submit_recognition_blueprint now.'
    ].join('\n');

    return aiClient.invokeStageTool('submit_recognition_blueprint', prompt, imageParts, 45000);
  }

  _reconcileAIBlueprint(aiArgs, strokes, clusters, pca, warnings) {
    const validCategories = ['animal', 'character', 'machine', 'vehicle', 'static'];
    const category = validCategories.includes(aiArgs.category) ? aiArgs.category : 'static';

    const rawComponents = Array.isArray(aiArgs.components) && aiArgs.components.length > 0
      ? aiArgs.components
      : null;

    if (!rawComponents) {
      warnings.push('Gemini 4 Live returned zero components; falling back to cluster-derived volumetric decomposition.');
      return this._buildLocalGeometricBlueprint(strokes, clusters, pca, warnings, aiArgs);
    }

    const components = rawComponents.map((rc, idx) => {
      const matchedIndices = Array.isArray(rc.matchedStrokeIndices)
        ? rc.matchedStrokeIndices.filter(i => Number.isInteger(i) && i >= 0 && i < strokes.length)
        : [];

      const matchedStrokes = matchedIndices.map(i => strokes[i]);
      const matchedPts = matchedStrokes.flatMap(s => s.resampled);

      // Anchor center & size using real matched strokes when present, or AI coordinates when inferred
      let center = this._vecFromArr(rc.centerWorld, pca.origin);
      let size = this._sizeFromArr(rc.sizeWorld, { x: 0.12, y: 0.12, z: 0.12 });
      let color = '#cbd5e1';
      let avgRadius = 0.035;

      if (matchedStrokes.length > 0) {
        const mpca = this._computePCAAndBounds(matchedPts);
        color = matchedStrokes[0].color;
        avgRadius = matchedStrokes.reduce((a, s) => a + s.radius, 0) / matchedStrokes.length;
        // Blend AI semantic bounds with real drawn stroke bounds so proportions stay faithful
        center = {
          x: THREE.MathUtils.lerp(mpca.origin.x, center.x, 0.25),
          y: THREE.MathUtils.lerp(mpca.origin.y, center.y, 0.25),
          z: THREE.MathUtils.lerp(mpca.origin.z, center.z, 0.25)
        };
        size = {
          x: Math.max(mpca.extents.x, size.x * 0.75, avgRadius * 2.2),
          y: Math.max(mpca.extents.y, size.y * 0.75, avgRadius * 2.2),
          z: Math.max(mpca.extents.z, size.z * 0.75, avgRadius * 2.2)
        };
      }

      // Build or validate spinePoints
      let spinePoints = [];
      if (Array.isArray(rc.spinePoints) && rc.spinePoints.length >= 2) {
        spinePoints = rc.spinePoints
          .map(p => this._vecFromArr(p, null))
          .filter(Boolean);
      }
      if (spinePoints.length < 2) {
        spinePoints = matchedStrokes.length > 0
          ? this._extractClusterSpine(matchedStrokes, center, size)
          : this._defaultSpineForBounds(center, size);
      }

      // Build profileRadii aligned with spinePoints
      let profileRadii = [];
      if (Array.isArray(rc.profileRadii) && rc.profileRadii.length > 0) {
        profileRadii = spinePoints.map((_, k) => {
          const srcIdx = Math.min(rc.profileRadii.length - 1, Math.floor((k / Math.max(1, spinePoints.length - 1)) * rc.profileRadii.length));
          const val = Number(rc.profileRadii[srcIdx]);
          return Number.isFinite(val) && val > 0.004 ? val : Math.max(0.015, Math.min(size.x, size.z) * 0.35);
        });
      } else {
        const baseR = Math.max(avgRadius * 1.35, Math.min(size.x, size.y, size.z) * 0.35);
        profileRadii = spinePoints.map((_, k) => {
          const t = spinePoints.length > 1 ? k / (spinePoints.length - 1) : 0.5;
          const taper = rc.role === 'limb' || rc.role === 'tail' ? (1.0 - 0.4 * t) : (0.85 + 0.25 * Math.sin(t * Math.PI));
          return Math.max(0.008, baseR * taper);
        });
      }

      const validGen = ['sdf_marching_cubes', 'rmf_loft', 'lathe_revolve', 'bevel_extrude'];
      const generatorHint = validGen.includes(rc.generatorHint) ? rc.generatorHint : 'sdf_marching_cubes';

      return {
        id: rc.id || `comp_${idx}`,
        name: rc.name || `part_${idx}`,
        role: rc.role || 'core',
        generatorHint,
        blendGroup: rc.blendGroup || (category === 'animal' || category === 'character' ? 'organic_body' : ''),
        symmetryMirror: Boolean(rc.symmetryMirror),
        bounds: { center, size },
        spinePoints,
        profileRadii,
        superellipseExp: THREE.MathUtils.clamp(Number(rc.superellipseExp) || (category === 'machine' || category === 'vehicle' ? 4.2 : 2.0), 1.4, 8.0),
        strokeIds: matchedStrokes.map(s => s.id),
        strokePoints: matchedStrokes.map(s => s.resampled),
        color,
        materialHint: rc.materialHint || (category === 'vehicle' || category === 'machine' ? 'painted_metal' : 'organic_skin'),
        flexibility: THREE.MathUtils.clamp(Number(rc.flexibility) || 0, 0, 1),
        closedLoop: matchedStrokes.some(s => s.closedLoop),
        inferred: matchedStrokes.length === 0
      };
    });

    const connections = Array.isArray(aiArgs.connections)
      ? aiArgs.connections
          .filter(c => c.parentId && c.childId)
          .map(c => ({
            parentId: c.parentId,
            childId: c.childId,
            jointType: c.jointType || 'fused',
            anchorWorld: this._vecFromArr(c.anchorWorld, pca.origin)
          }))
      : this._inferConnections(components);

    return {
      label: aiArgs.label || 'Reconstructed Object',
      category,
      confidence: THREE.MathUtils.clamp(Number(aiArgs.confidence) || 0.78, 0, 1),
      description: aiArgs.description || '3D object reconstructed from VR air strokes.',
      estimatedDepthRatio: THREE.MathUtils.clamp(Number(aiArgs.estimatedDepthRatio) || 0.45, 0.15, 1.5),
      bilateralSymmetry: aiArgs.bilateralSymmetry ?? (pca.symmetryScore > 0.65),
      principalAxes: pca,
      components,
      connections
    };
  }

  // ---------------------------------------------------------------------------
  // 6. Local Geometric Reconstruction Mode (Offline / Non-AI Fallback)
  // ---------------------------------------------------------------------------
  _buildLocalGeometricBlueprint(strokes, clusters, pca, warnings, partialAi = null) {
    // Classify purely from geometry heuristics without faking semantic AI
    const aspectY = pca.extents.y / Math.max(0.05, pca.extents.x);
    const hasClosedLoops = clusters.some(c => c.closedLoop);

    const components = clusters.map((c, idx) => {
      const spine = this._extractClusterSpine(c.strokes, c.bounds.center, c.bounds.size);
      const isLargest = idx === 0 || c.bounds.size.x * c.bounds.size.y >= pca.extents.x * pca.extents.y * 0.25;
      const thinRatio = Math.max(c.bounds.size.x, c.bounds.size.y, c.bounds.size.z) /
        Math.max(0.02, Math.min(c.bounds.size.x, c.bounds.size.y, c.bounds.size.z));

      let generatorHint = 'sdf_marching_cubes';
      if (thinRatio > 3.2 && !c.closedLoop) {
        generatorHint = 'rmf_loft';
      } else if (c.closedLoop && c.pca.planarity > 0.85) {
        generatorHint = 'bevel_extrude';
      }

      const baseR = Math.max(c.avgRadius * 1.6, Math.min(c.bounds.size.x, c.bounds.size.y, c.bounds.size.z) * 0.34);
      const profileRadii = spine.map((_, k) => {
        const t = spine.length > 1 ? k / (spine.length - 1) : 0.5;
        return Math.max(0.008, baseR * (0.82 + 0.28 * Math.sin(t * Math.PI)));
      });

      return {
        id: `cluster_${idx}`,
        name: isLargest ? 'core_body' : `component_${idx}`,
        role: isLargest ? 'core' : (thinRatio > 3.0 ? 'limb' : 'prop'),
        generatorHint,
        blendGroup: generatorHint === 'sdf_marching_cubes' ? 'local_sdf_union' : '',
        symmetryMirror: false,
        bounds: {
          center: { ...c.bounds.center },
          size: { ...c.bounds.size }
        },
        spinePoints: spine,
        profileRadii,
        superellipseExp: 2.2,
        strokeIds: c.strokeIds,
        strokePoints: c.strokes.map(s => s.resampled),
        color: c.dominantColor,
        materialHint: hasClosedLoops && aspectY < 0.8 ? 'painted_metal' : 'clay_organic',
        flexibility: thinRatio > 4.0 ? 0.35 : 0.0,
        closedLoop: c.closedLoop,
        inferred: false
      };
    });

    if (clusters.length === 1 && pca.planarity > 0.8) {
      warnings.push('Single planar stroke cluster detected; inflating 3D depth volume mathematically.');
    }

    return {
      label: partialAi?.label || 'Geometric Sketch Object',
      category: 'static',
      confidence: 0.65,
      description: 'Pure geometric decomposition from 3D stroke clusters (Local Mode).',
      estimatedDepthRatio: 0.45,
      bilateralSymmetry: pca.symmetryScore > 0.68,
      principalAxes: pca,
      components,
      connections: this._inferConnections(components)
    };
  }

  // ---------------------------------------------------------------------------
  // 7. Missing Depth Completion & Symmetry Mirroring
  // ---------------------------------------------------------------------------
  _completeMissingDepthAndMirrors(blueprint, pca, warnings) {
    const minDepth = Math.max(0.04, Math.max(pca.extents.x, pca.extents.y) * (blueprint.estimatedDepthRatio || 0.35));

    // 1. Inflate flat/planar components so they have genuine 3D volume
    for (const comp of blueprint.components) {
      const s = comp.bounds.size;
      if (s.z < minDepth * 0.45 && pca.planarity > 0.72) {
        s.z = minDepth * (comp.role === 'core' ? 0.85 : 0.55);
        warnings.push(`Completed missing Z-depth on "${comp.name}" (${s.z.toFixed(3)}m).`);
      }
      s.x = Math.max(0.025, s.x);
      s.y = Math.max(0.025, s.y);
      s.z = Math.max(0.025, s.z);
    }

    // 2. Mirror unilateral components if symmetryMirror is set and no counterpart exists
    if (blueprint.bilateralSymmetry) {
      const planeOrigin = new THREE.Vector3(pca.symmetryPlane.point.x, pca.symmetryPlane.point.y, pca.symmetryPlane.point.z);
      const planeNormal = new THREE.Vector3(pca.symmetryPlane.normal.x, pca.symmetryPlane.normal.y, pca.symmetryPlane.normal.z).normalize();

      const additions = [];
      for (const comp of blueprint.components) {
        if (!comp.symmetryMirror) continue;
        const cPos = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
        const signed = cPos.clone().sub(planeOrigin).dot(planeNormal);
        if (Math.abs(signed) < Math.max(comp.bounds.size.x, 0.04) * 0.65) continue;

        const mirrorCenter = cPos.clone().addScaledVector(planeNormal, -2 * signed);
        // Avoid duplicating if a drawn component already occupies the mirrored space
        const alreadyExists = blueprint.components.some(other => {
          if (other.id === comp.id) return false;
          const d = Math.hypot(
            other.bounds.center.x - mirrorCenter.x,
            other.bounds.center.y - mirrorCenter.y,
            other.bounds.center.z - mirrorCenter.z
          );
          return d < Math.max(0.08, comp.bounds.size.length() * 0.55);
        });
        if (alreadyExists) continue;

        const mirrorSpine = comp.spinePoints.map(pt => {
          const v = new THREE.Vector3(pt.x, pt.y, pt.z);
          const sd = v.clone().sub(planeOrigin).dot(planeNormal);
          v.addScaledVector(planeNormal, -2 * sd);
          return { x: v.x, y: v.y, z: v.z };
        });

        const mirrorStrokes = (comp.strokePoints || []).map(arr =>
          arr.map(pt => {
            const v = new THREE.Vector3(pt.x, pt.y, pt.z);
            const sd = v.clone().sub(planeOrigin).dot(planeNormal);
            v.addScaledVector(planeNormal, -2 * sd);
            return { x: v.x, y: v.y, z: v.z };
          })
        );

        additions.push({
          ...comp,
          id: `${comp.id}_mirror`,
          name: comp.name.endsWith('_L')
            ? comp.name.replace(/_L$/, '_R')
            : comp.name.endsWith('_R')
              ? comp.name.replace(/_R$/, '_L')
              : `${comp.name}_mirror`,
          symmetryMirror: false,
          bounds: {
            center: { x: mirrorCenter.x, y: mirrorCenter.y, z: mirrorCenter.z },
            size: { ...comp.bounds.size }
          },
          spinePoints: mirrorSpine,
          profileRadii: [...comp.profileRadii],
          strokePoints: mirrorStrokes,
          inferred: true
        });
      }

      if (additions.length > 0) {
        blueprint.components.push(...additions);
        warnings.push(`Added ${additions.length} mirrored symmetric component(s).`);
      }
    }

    // Recompute connections after mirroring
    if (!blueprint.connections || blueprint.connections.length === 0) {
      blueprint.connections = this._inferConnections(blueprint.components);
    }
  }

  _extractClusterSpine(strokes, center, size) {
    // Prefer the longest continuous stroke resampled to 7 control points
    const longest = strokes.slice().sort((a, b) => b.length - a.length)[0];
    if (longest && longest.resampled.length >= 2) {
      const vecs = longest.resampled.map(p => new THREE.Vector3(p.x, p.y, p.z));
      const sampled = this._resamplePolyline(vecs, 7);
      return sampled.map(v => ({ x: v.x, y: v.y, z: v.z }));
    }
    return this._defaultSpineForBounds(center, size);
  }

  _defaultSpineForBounds(center, size) {
    // Align spine along dominant axis of component bounds
    const halfX = size.x * 0.42;
    const halfY = size.y * 0.42;
    const halfZ = size.z * 0.42;
    if (size.y >= size.x && size.y >= size.z) {
      return [
        { x: center.x, y: center.y - halfY, z: center.z },
        { x: center.x, y: center.y, z: center.z },
        { x: center.x, y: center.y + halfY, z: center.z }
      ];
    }
    if (size.z >= size.x) {
      return [
        { x: center.x, y: center.y, z: center.z - halfZ },
        { x: center.x, y: center.y, z: center.z },
        { x: center.x, y: center.y, z: center.z + halfZ }
      ];
    }
    return [
      { x: center.x - halfX, y: center.y, z: center.z },
      { x: center.x, y: center.y, z: center.z },
      { x: center.x + halfX, y: center.y, z: center.z }
    ];
  }

  _inferConnections(components) {
    if (components.length <= 1) return [];
    const core = components.find(c => c.role === 'core') || components[0];
    const connections = [];
    for (const c of components) {
      if (c.id === core.id) continue;
      // Anchor at midpoint between component and core
      const anchor = {
        x: (core.bounds.center.x + c.bounds.center.x) * 0.5,
        y: (core.bounds.center.y + c.bounds.center.y) * 0.5,
        z: (core.bounds.center.z + c.bounds.center.z) * 0.5
      };
      connections.push({
        parentId: core.id,
        childId: c.id,
        jointType: c.role === 'wheel' ? 'wheel_axle' : (c.role === 'limb' ? 'ball' : 'fused'),
        anchorWorld: anchor
      });
    }
    return connections;
  }

  // ---------------------------------------------------------------------------
  // 8. Validation Gate
  // ---------------------------------------------------------------------------
  _validateBlueprint(bp) {
    const errors = [];
    const warnings = [];

    if (!bp || typeof bp !== 'object') {
      errors.push('Blueprint is null or invalid.');
      return { valid: false, errors, warnings };
    }
    if (!Array.isArray(bp.components) || bp.components.length === 0) {
      errors.push('Blueprint contains zero reconstructible components.');
      return { valid: false, errors, warnings };
    }

    const seenIds = new Set();
    for (const comp of bp.components) {
      if (!comp.id || seenIds.has(comp.id)) {
        comp.id = `${comp.id || 'part'}_${seenIds.size}`;
      }
      seenIds.add(comp.id);

      const c = comp.bounds?.center;
      const s = comp.bounds?.size;
      if (!this._isFiniteVec(c) || !this._isFiniteVec(s)) {
        errors.push(`Component "${comp.name}" has non-finite bounds.`);
        continue;
      }
      if (s.x <= 0 || s.y <= 0 || s.z <= 0) {
        errors.push(`Component "${comp.name}" has zero or negative volume extents.`);
        continue;
      }
      if (!Array.isArray(comp.spinePoints) || comp.spinePoints.length < 2) {
        errors.push(`Component "${comp.name}" lacks a valid 3D spine (>=2 points).`);
        continue;
      }
      for (const sp of comp.spinePoints) {
        if (!this._isFiniteVec(sp)) {
          errors.push(`Component "${comp.name}" contains NaN/Infinity in spinePoints.`);
          break;
        }
      }
      if (!Array.isArray(comp.profileRadii) || comp.profileRadii.length !== comp.spinePoints.length) {
        warnings.push(`Normalized profileRadii length for "${comp.name}".`);
        const fallbackR = Math.max(0.012, Math.min(s.x, s.y, s.z) * 0.3);
        comp.profileRadii = comp.spinePoints.map((_, i) => comp.profileRadii?.[i] || fallbackR);
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  }

  // ---------------------------------------------------------------------------
  // Utility Helpers
  // ---------------------------------------------------------------------------
  _isFiniteVec(v) {
    return v && Number.isFinite(v.x) && Number.isFinite(v.y) && Number.isFinite(v.z);
  }

  _vecFromArr(arr, fallback) {
    if (Array.isArray(arr) && arr.length >= 3 &&
      Number.isFinite(arr[0]) && Number.isFinite(arr[1]) && Number.isFinite(arr[2])) {
      return { x: Number(arr[0]), y: Number(arr[1]), z: Number(arr[2]) };
    }
    return fallback ? { ...fallback } : null;
  }

  _sizeFromArr(arr, fallback) {
    if (Array.isArray(arr) && arr.length >= 3 &&
      Number.isFinite(arr[0]) && Number.isFinite(arr[1]) && Number.isFinite(arr[2])) {
      return {
        x: Math.max(0.02, Math.abs(Number(arr[0]))),
        y: Math.max(0.02, Math.abs(Number(arr[1]))),
        z: Math.max(0.02, Math.abs(Number(arr[2])))
      };
    }
    return { ...fallback };
  }

  _roundVec(v) {
    return {
      x: Number(v.x.toFixed(3)),
      y: Number(v.y.toFixed(3)),
      z: Number(v.z.toFixed(3))
    };
  }

  _roundVecArray(v) {
    return [Number(v.x.toFixed(3)), Number(v.y.toFixed(3)), Number(v.z.toFixed(3))];
  }
}
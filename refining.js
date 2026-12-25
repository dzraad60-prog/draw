import * as THREE from 'three';

/**
 * RefiningEngine (Stage 3 — Refinement)
 * ---------------------------------------
 * Upgrades Stage 2 base manifold geometry with curved subdivision,
 * procedural 3D micro-detail displacement, stroke color projection,
 * clean padded UV unwrapping, and procedural PBR texture maps.
 */
export class RefiningEngine {
  constructor() {
    this.stage = 3;
    this.stageName = 'Refinement';
  }

  getToolDeclaration() {
    return {
      name: 'submit_refinement_plan',
      description:
        'Specify fine surface detailing, anatomical/structural refinement, surface imperfections, and PBR material recipes for each reconstructed 3D part.',
      parameters: {
        type: 'OBJECT',
        properties: {
          styleSummary: {
            type: 'STRING',
            description: 'Overall realistic material and surface detailing strategy.'
          },
          partMaterials: {
            type: 'ARRAY',
            items: {
              type: 'OBJECT',
              properties: {
                partId: { type: 'STRING' },
                materialType: {
                  type: 'STRING',
                  enum: [
                    'organic_skin',
                    'scales',
                    'fur_feathers',
                    'painted_metal',
                    'brushed_metal',
                    'wood',
                    'stone_clay',
                    'rubber',
                    'ceramic_glass',
                    'fabric'
                  ]
                },
                primaryHex: { type: 'STRING', description: 'Hex albedo color like #3a6ea5.' },
                secondaryHex: { type: 'STRING', description: 'Accent/cavity/mottling hex color.' },
                detailPattern: {
                  type: 'STRING',
                  enum: ['cellular_scales', 'organic_pores', 'panel_seams', 'anisotropic_grain', 'hammered_pitting', 'smooth']
                },
                displacementScale: {
                  type: 'NUMBER',
                  description: 'Physical surface relief depth in meters (0.0 to 0.008).'
                },
                roughnessBase: { type: 'NUMBER', description: '0.08 to 0.95' },
                metalnessBase: { type: 'NUMBER', description: '0.0 to 1.0' },
                clearcoat: { type: 'NUMBER', description: '0.0 to 1.0 (cars, ceramic, wet eyes/shells)' },
                sheen: { type: 'NUMBER', description: '0.0 to 1.0 (fur, feathers, fabric)' },
                wearImperfections: { type: 'NUMBER', description: '0.0 to 1.0 edge wear, scratches & cavity dirt.' },
                subdivide: { type: 'BOOLEAN', description: 'True to apply curved subdivision before micro-detailing.' }
              },
              required: ['partId', 'materialType', 'roughnessBase', 'metalnessBase']
            }
          }
        },
        required: ['partMaterials']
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
      const { asset, blueprint, strokes = [], aiClient = null, mode = 'gemini4-live' } = input || {};
      if (!asset || !Array.isArray(asset.parts) || asset.parts.length === 0) {
        errors.push('Invalid ReconstructedAsset supplied to RefiningEngine.');
        return this._fail(errors, warnings);
      }

      let aiMaterialMap = new Map();
      if (mode === 'gemini4-live') {
        if (!aiClient) {
          errors.push('Gemini 4 Live client missing in gemini4-live mode.');
          return this._fail(errors, warnings);
        }
        onProgress(0.1, 'Stage 3/5 — Querying Gemini 4 Live for PBR & surface detail specs...');
        const res = await this._queryGeminiRefinementPlan(aiClient, asset, blueprint);
        const list = res?.args?.partMaterials || [];
        for (const item of list) {
          if (item.partId) aiMaterialMap.set(item.partId, item);
        }
      }

      // Flatten stroke samples for accurate color projection onto refined surface
      const strokeSamples = this._buildStrokeColorSamples(strokes);
      const textureCache = new Map();

      let totalVertices = 0;
      let totalTriangles = 0;
      let materialsBuilt = 0;

      for (let i = 0; i < asset.parts.length; i++) {
        const part = asset.parts[i];
        const basePct = 0.18 + (i / asset.parts.length) * 0.72;
        onProgress(basePct, `Stage 3/5 — Refining "${part.name}" topology & PBR maps...`);

        const spec = this._resolveMaterialSpec(part, blueprint, aiMaterialMap.get(part.id));

        // 1. Curved Subdivision (on shared-vertex manifold topology before UV split)
        let geo = part.geometry;
        const triCount = (geo.getIndex()?.count || 0) / 3;
        if (spec.subdivide && triCount > 0 && triCount < 5500) {
          geo = this._curvedMidpointSubdivide(geo);
        }

        // 2. Procedural 3D Micro-Displacement (structural/anatomical fine relief)
        if (spec.displacementScale > 0.0001) {
          this._applyProceduralDisplacement(geo, spec);
        }

        // 3. Recompute clean normals after displacement
        geo.computeVertexNormals();

        // 4. Compute local curvature AO + project drawn stroke colors onto vertices
        const vertexColorData = this._computeCurvatureAndStrokeColors(geo, spec, strokeSamples);

        // 5. Unwrap padded 6-chart Triplanar UV Atlas (splits UV seams cleanly)
        const unwrappedGeo = this._unwrapTriplanarAtlasUVs(geo, vertexColorData);
        geo.dispose();

        // 6. Synthesize procedural 512x512 PBR Texture Set (cached by material signature)
        const cacheKey = `${spec.materialType}_${spec.detailPattern}_${spec.primaryHex}_${spec.secondaryHex}_${Math.round(spec.wearImperfections * 10)}`;
        let maps = textureCache.get(cacheKey);
        if (!maps) {
          maps = this._generatePBRTextureSet(spec);
          textureCache.set(cacheKey, maps);
        }

        // 7. Build standard GLB-compatible MeshPhysicalMaterial
        const pbrMat = new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(0xffffff), // Modulated cleanly by vertexColors (stroke + AO) & map
          vertexColors: true,
          map: maps.map,
          normalMap: maps.normalMap,
          normalScale: new THREE.Vector2(spec.normalStrength, spec.normalStrength),
          roughnessMap: maps.roughnessMap,
          roughness: spec.roughnessBase,
          metalnessMap: maps.metalnessMap,
          metalness: spec.metalnessBase,
          clearcoat: spec.clearcoat,
          clearcoatRoughness: 0.14,
          sheen: spec.sheen,
          sheenRoughness: 0.72,
          sheenColor: new THREE.Color(spec.secondaryHex)
        });

        // Swap cleanly on the mesh
        if (part.mesh.material) part.mesh.material.dispose();
        part.mesh.material = pbrMat;
        part.mesh.geometry = unwrappedGeo;
        part.geometry = unwrappedGeo;
        part.materialSpec = spec;
        part.bounds = unwrappedGeo.boundingBox.clone();
        part.vertexCount = unwrappedGeo.getAttribute('position').count;
        part.triangleCount = Math.floor((unwrappedGeo.getIndex()?.count || unwrappedGeo.getAttribute('position').count) / 3);

        totalVertices += part.vertexCount;
        totalTriangles += part.triangleCount;
        materialsBuilt++;
      }

      asset.totalVertices = totalVertices;
      asset.totalTriangles = totalTriangles;

      onProgress(0.95, 'Stage 3/5 — Validating UVs, normals, tangents & PBR textures...');
      const validation = this._validateRefinedAsset(asset);
      warnings.push(...validation.warnings);
      if (!validation.valid) {
        errors.push(...validation.errors);
        return this._fail(errors, warnings);
      }

      onProgress(1.0, 'Stage 3/5 — Refinement & PBR synthesis complete.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: asset,
        metrics: {
          totalVertices,
          totalTriangles,
          materialsBuilt,
          textureSetsGenerated: textureCache.size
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

  async _queryGeminiRefinementPlan(aiClient, asset, blueprint) {
    const partSummaries = asset.parts.map(p => ({
      partId: p.id,
      name: p.name,
      role: p.role,
      color: p.componentRef?.color,
      materialHint: p.componentRef?.materialHint,
      triangles: p.triangleCount
    }));

    const prompt = [
      'STAGE 3 — SURFACE REFINEMENT, DETAILING & PBR MATERIALS.',
      `Object: "${blueprint.label}" (${blueprint.category}) — ${blueprint.description}`,
      `Reconstructed Parts: ${JSON.stringify(partSummaries)}`,
      '',
      'Provide realistic PBR material recipes, anatomical/structural detail patterns, surface imperfections, and displacement scales per partId.',
      'Call submit_refinement_plan now.'
    ].join('\n');

    return aiClient.invokeStageTool('submit_refinement_plan', prompt, [], 35000);
  }

  // ---------------------------------------------------------------------------
  // Material Recipe Resolution
  // ---------------------------------------------------------------------------
  _resolveMaterialSpec(part, blueprint, aiMat = null) {
    const hint = (part.componentRef?.materialHint || '').toLowerCase();
    const cat = blueprint.category || 'static';
    const baseHex = aiMat?.primaryHex || part.componentRef?.color || '#94a3b8';
    const baseCol = new THREE.Color(baseHex);
    const secCol = aiMat?.secondaryHex
      ? new THREE.Color(aiMat.secondaryHex)
      : baseCol.clone().offsetHSL(0.02, -0.08, -0.14);

    let materialType = aiMat?.materialType;
    if (!materialType) {
      if (part.role === 'wheel' || hint.includes('rubber')) materialType = 'rubber';
      else if (hint.includes('scale')) materialType = 'scales';
      else if (hint.includes('fur') || hint.includes('feather')) materialType = 'fur_feathers';
      else if (hint.includes('wood')) materialType = 'wood';
      else if (hint.includes('steel') || hint.includes('chrome')) materialType = 'brushed_metal';
      else if (hint.includes('metal') || cat === 'vehicle' || cat === 'machine') materialType = 'painted_metal';
      else if (hint.includes('glass') || hint.includes('ceramic')) materialType = 'ceramic_glass';
      else if (cat === 'animal' || cat === 'character') materialType = 'organic_skin';
      else materialType = 'stone_clay';
    }

    const defaults = {
      organic_skin:   { rough: 0.58, metal: 0.0, coat: 0.08, sheen: 0.12, pattern: 'organic_pores', disp: 0.0022, norm: 0.85 },
      scales:         { rough: 0.42, metal: 0.05, coat: 0.25, sheen: 0.0,  pattern: 'cellular_scales', disp: 0.0042, norm: 1.15 },
      fur_feathers:   { rough: 0.84, metal: 0.0, coat: 0.0,  sheen: 0.65, pattern: 'anisotropic_grain', disp: 0.0032, norm: 0.95 },
      painted_metal:  { rough: 0.28, metal: 0.45, coat: 0.72, sheen: 0.0,  pattern: 'panel_seams', disp: 0.0018, norm: 0.8 },
      brushed_metal:  { rough: 0.34, metal: 0.88, coat: 0.15, sheen: 0.0,  pattern: 'anisotropic_grain', disp: 0.0012, norm: 0.85 },
      wood:           { rough: 0.68, metal: 0.0, coat: 0.12, sheen: 0.0,  pattern: 'anisotropic_grain', disp: 0.0025, norm: 0.95 },
      stone_clay:     { rough: 0.82, metal: 0.02, coat: 0.0,  sheen: 0.0,  pattern: 'hammered_pitting', disp: 0.0035, norm: 1.05 },
      rubber:         { rough: 0.86, metal: 0.0, coat: 0.0,  sheen: 0.0,  pattern: 'hammered_pitting', disp: 0.002, norm: 0.9 },
      ceramic_glass:  { rough: 0.14, metal: 0.05, coat: 0.9,  sheen: 0.0,  pattern: 'smooth', disp: 0.0005, norm: 0.4 },
      fabric:         { rough: 0.9,  metal: 0.0, coat: 0.0,  sheen: 0.55, pattern: 'anisotropic_grain', disp: 0.0018, norm: 0.85 }
    }[materialType] || { rough: 0.6, metal: 0.05, coat: 0.1, sheen: 0.0, pattern: 'organic_pores', disp: 0.002, norm: 0.8 };

    const bSize = part.bounds?.getSize(new THREE.Vector3()) || new THREE.Vector3(0.3, 0.3, 0.3);
    const maxDim = Math.max(0.08, bSize.x, bSize.y, bSize.z);
    const maxSafeDisp = maxDim * 0.022;

    return {
      materialType,
      primaryHex: `#${baseCol.getHexString()}`,
      secondaryHex: `#${secCol.getHexString()}`,
      detailPattern: aiMat?.detailPattern || defaults.pattern,
      displacementScale: THREE.MathUtils.clamp(Number(aiMat?.displacementScale ?? defaults.disp), 0, maxSafeDisp),
      roughnessBase: THREE.MathUtils.clamp(Number(aiMat?.roughnessBase ?? defaults.rough), 0.08, 0.96),
      metalnessBase: THREE.MathUtils.clamp(Number(aiMat?.metalnessBase ?? defaults.metal), 0.0, 1.0),
      clearcoat: THREE.MathUtils.clamp(Number(aiMat?.clearcoat ?? defaults.coat), 0.0, 1.0),
      sheen: THREE.MathUtils.clamp(Number(aiMat?.sheen ?? defaults.sheen), 0.0, 1.0),
      wearImperfections: THREE.MathUtils.clamp(Number(aiMat?.wearImperfections ?? 0.45), 0.0, 1.0),
      normalStrength: defaults.norm,
      subdivide: aiMat?.subdivide ?? (part.triangleCount < 4200)
    };
  }

  // ---------------------------------------------------------------------------
  // 1. Curved Phong / PN-Triangle Midpoint Subdivision
  // ---------------------------------------------------------------------------
  _curvedMidpointSubdivide(geometry) {
    geometry.computeVertexNormals();
    const pos = geometry.getAttribute('position');
    const norm = geometry.getAttribute('normal');
    const idx = geometry.getIndex();
    if (!pos || !norm || !idx) return geometry;

    const newVerts = Array.from(pos.array);
    const edgeMidCache = new Map();

    const pA = new THREE.Vector3();
    const pB = new THREE.Vector3();
    const nA = new THREE.Vector3();
    const nB = new THREE.Vector3();
    const edge = new THREE.Vector3();

    const getMidpoint = (iA, iB) => {
      const key = iA < iB ? `${iA}_${iB}` : `${iB}_${iA}`;
      const cached = edgeMidCache.get(key);
      if (cached !== undefined) return cached;

      pA.fromBufferAttribute(pos, iA);
      pB.fromBufferAttribute(pos, iB);
      nA.fromBufferAttribute(norm, iA).normalize();
      nB.fromBufferAttribute(norm, iB).normalize();

      // Phong tessellation tangent-plane projection (smoothly curves silhouettes)
      edge.subVectors(pB, pA);
      const projA = pA.clone().add(edge.clone().multiplyScalar(0.5)).addScaledVector(nA, -0.5 * edge.dot(nA));
      const projB = pB.clone().add(edge.clone().multiplyScalar(-0.5)).addScaledVector(nB, 0.5 * edge.dot(nB));
      const linearMid = pA.clone().lerp(pB, 0.5);
      const curvedMid = projA.lerp(projB, 0.5);
      const finalMid = linearMid.lerp(curvedMid, 0.55);

      const newIdx = newVerts.length / 3;
      newVerts.push(finalMid.x, finalMid.y, finalMid.z);
      edgeMidCache.set(key, newIdx);
      return newIdx;
    };

    const newIndices = [];
    const arr = idx.array;
    for (let t = 0; t + 2 < arr.length; t += 3) {
      const a = arr[t];
      const b = arr[t + 1];
      const c = arr[t + 2];
      const mab = getMidpoint(a, b);
      const mbc = getMidpoint(b, c);
      const mca = getMidpoint(c, a);

      newIndices.push(a, mab, mca);
      newIndices.push(mab, b, mbc);
      newIndices.push(mca, mbc, c);
      newIndices.push(mab, mbc, mca);
    }

    const out = new THREE.BufferGeometry();
    out.setAttribute('position', new THREE.Float32BufferAttribute(newVerts, 3));
    out.setIndex(newIndices);
    out.computeVertexNormals();
    out.computeBoundingBox();
    out.computeBoundingSphere();
    return out;
  }

  // ---------------------------------------------------------------------------
  // 2. 3D Procedural Micro-Displacement (FBM, Worley, Panel Grooves)
  // ---------------------------------------------------------------------------
  _applyProceduralDisplacement(geometry, spec) {
    const pos = geometry.getAttribute('position');
    const norm = geometry.getAttribute('normal');
    if (!pos || !norm) return;

    const scale = spec.displacementScale;
    const freq = spec.detailPattern === 'cellular_scales' ? 28.0 : spec.detailPattern === 'panel_seams' ? 12.0 : 22.0;

    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const z = pos.getZ(i);
      const nx = norm.getX(i);
      const ny = norm.getY(i);
      const nz = norm.getZ(i);

      let disp = 0;
      if (spec.detailPattern === 'cellular_scales') {
        const w = this._worley3D(x * freq, y * freq, z * freq);
        disp = (0.5 - w) * 1.4;
      } else if (spec.detailPattern === 'panel_seams') {
        const gx = Math.abs((x * freq) - Math.round(x * freq));
        const gy = Math.abs((y * freq) - Math.round(y * freq));
        const seam = Math.min(gx, gy);
        disp = seam < 0.06 ? -0.85 : 0.12 * this._fbm3D(x * 8, y * 8, z * 8);
      } else if (spec.detailPattern === 'anisotropic_grain') {
        const f = this._fbm3D(x * freq * 0.4, y * freq * 2.2, z * freq * 0.4);
        disp = (f - 0.5) * 1.1;
      } else {
        const f = this._fbm3D(x * freq, y * freq, z * freq);
        disp = (f - 0.5) * 1.2;
      }

      pos.setXYZ(i, x + nx * disp * scale, y + ny * disp * scale, z + nz * disp * scale);
    }

    pos.needsUpdate = true;
    geometry.computeBoundingBox();
    geometry.computeBoundingSphere();
  }

  // ---------------------------------------------------------------------------
  // 3. Curvature Ambient Occlusion & Stroke Color Projection
  // ---------------------------------------------------------------------------
  _buildStrokeColorSamples(strokes) {
    const samples = [];
    for (const s of strokes) {
      if (!s.points?.length) continue;
      const col = new THREE.Color(s.color || '#ffffff');
      const stride = Math.max(1, Math.floor(s.points.length / 24));
      for (let i = 0; i < s.points.length; i += stride) {
        const p = s.points[i];
        samples.push({ x: p.x, y: p.y, z: p.z, r: col.r, g: col.g, b: col.b, radius: s.radius || 0.025 });
      }
    }
    return samples;
  }

  _computeCurvatureAndStrokeColors(geometry, spec, strokeSamples) {
    const pos = geometry.getAttribute('position');
    const norm = geometry.getAttribute('normal');
    const idx = geometry.getIndex();
    const count = pos.count;

    // Build 1-ring adjacency for concavity/AO estimation
    const neighbors = Array.from({ length: count }, () => []);
    if (idx) {
      const arr = idx.array;
      for (let t = 0; t + 2 < arr.length; t += 3) {
        const a = arr[t], b = arr[t + 1], c = arr[t + 2];
        neighbors[a].push(b, c);
        neighbors[b].push(a, c);
        neighbors[c].push(a, b);
      }
    }

    const baseCol = new THREE.Color(spec.primaryHex);
    const secCol = new THREE.Color(spec.secondaryHex);
    const outColors = new Float32Array(count * 3);
    const wear = spec.wearImperfections;

    for (let i = 0; i < count; i++) {
      const vx = pos.getX(i), vy = pos.getY(i), vz = pos.getZ(i);
      const nx = norm.getX(i), ny = norm.getY(i), nz = norm.getZ(i);

      // Curvature approximation: average signed projection of neighbor offsets onto normal
      let curvature = 0;
      const nbrs = neighbors[i];
      if (nbrs.length > 0) {
        let sumProj = 0;
        let sumLen = 0;
        for (let k = 0; k < nbrs.length; k++) {
          const j = nbrs[k];
          const dx = pos.getX(j) - vx;
          const dy = pos.getY(j) - vy;
          const dz = pos.getZ(j) - vz;
          const len = Math.hypot(dx, dy, dz);
          if (len > 1e-6) {
            sumProj += (dx * nx + dy * ny + dz * nz) / len;
            sumLen++;
          }
        }
        if (sumLen > 0) curvature = sumProj / sumLen; // >0 concave cavity, <0 convex ridge
      }

      const ao = THREE.MathUtils.clamp(1.0 - Math.max(0, curvature) * (1.2 + wear * 1.1), 0.42, 1.0);
      const edgeHighlight = THREE.MathUtils.clamp(Math.max(0, -curvature) * wear * 0.45, 0, 0.28);

      // Project nearest user stroke colors cleanly onto vertex
      let r = THREE.MathUtils.lerp(baseCol.r, secCol.r, Math.max(0, curvature) * 0.6);
      let g = THREE.MathUtils.lerp(baseCol.g, secCol.g, Math.max(0, curvature) * 0.6);
      let b = THREE.MathUtils.lerp(baseCol.b, secCol.b, Math.max(0, curvature) * 0.6);

      if (strokeSamples.length > 0) {
        let wSum = 0;
        let sr = 0, sg = 0, sb = 0;
        let minD2 = Infinity;
        for (let s = 0; s < strokeSamples.length; s++) {
          const sp = strokeSamples[s];
          const d2 = (vx - sp.x) ** 2 + (vy - sp.y) ** 2 + (vz - sp.z) ** 2;
          if (d2 < minD2) minD2 = d2;
          const influence = 1 / (d2 + 0.0025);
          wSum += influence;
          sr += sp.r * influence;
          sg += sp.g * influence;
          sb += sp.b * influence;
        }
        if (wSum > 0 && minD2 < 0.09) {
          const blend = THREE.MathUtils.clamp(1 - Math.sqrt(minD2) / 0.3, 0.15, 0.72);
          r = THREE.MathUtils.lerp(r, sr / wSum, blend);
          g = THREE.MathUtils.lerp(g, sg / wSum, blend);
          b = THREE.MathUtils.lerp(b, sb / wSum, blend);
        }
      }

      const i3 = i * 3;
      outColors[i3] = THREE.MathUtils.clamp(r * ao + edgeHighlight, 0, 1);
      outColors[i3 + 1] = THREE.MathUtils.clamp(g * ao + edgeHighlight, 0, 1);
      outColors[i3 + 2] = THREE.MathUtils.clamp(b * ao + edgeHighlight, 0, 1);
    }

    return outColors;
  }

  // ---------------------------------------------------------------------------
  // 4. Padded 6-Chart Triplanar UV Atlas Unwrapping + Tangents
  // ---------------------------------------------------------------------------
  _unwrapTriplanarAtlasUVs(geometry, vertexColors) {
    const pos = geometry.getAttribute('position');
    const norm = geometry.getAttribute('normal');
    const idx = geometry.getIndex();
    geometry.computeBoundingBox();
    const box = geometry.boundingBox;
    const min = box.min;
    const size = box.getSize(new THREE.Vector3());
    const invX = 1 / Math.max(0.02, size.x);
    const invY = 1 / Math.max(0.02, size.y);
    const invZ = 1 / Math.max(0.02, size.z);

    // 3x2 Atlas tiles (6 face directions: +X, -X, +Y, -Y, +Z, -Z) with margin padding
    const tileW = 1 / 3;
    const tileH = 1 / 2;
    const pad = 0.015;

    const getChartId = (nx, ny, nz) => {
      const ax = Math.abs(nx), ay = Math.abs(ny), az = Math.abs(nz);
      if (ax >= ay && ax >= az) return nx >= 0 ? 0 : 1;
      if (ay >= ax && ay >= az) return ny >= 0 ? 2 : 3;
      return nz >= 0 ? 4 : 5;
    };

    const projectUV = (chart, vx, vy, vz) => {
      const nx = THREE.MathUtils.clamp((vx - min.x) * invX, 0, 1);
      const ny = THREE.MathUtils.clamp((vy - min.y) * invY, 0, 1);
      const nz = THREE.MathUtils.clamp((vz - min.z) * invZ, 0, 1);

      let u = 0, v = 0;
      if (chart === 0) { u = nz; v = ny; }
      else if (chart === 1) { u = 1 - nz; v = ny; }
      else if (chart === 2) { u = nx; v = nz; }
      else if (chart === 3) { u = nx; v = 1 - nz; }
      else if (chart === 4) { u = nx; v = ny; }
      else { u = 1 - nx; v = ny; }

      const col = chart % 3;
      const row = Math.floor(chart / 3);
      return [
        col * tileW + pad + u * (tileW - pad * 2),
        row * tileH + pad + v * (tileH - pad * 2)
      ];
    };

    const arr = idx ? idx.array : Array.from({ length: pos.count }, (_, i) => i);
    const outPos = [];
    const outNorm = [];
    const outUV = [];
    const outCol = [];
    const outIndices = [];
    const splitVertCache = new Map();

    const getSplitVertex = (origIdx, chartId) => {
      const key = `${origIdx}_${chartId}`;
      const cached = splitVertCache.get(key);
      if (cached !== undefined) return cached;

      const vx = pos.getX(origIdx), vy = pos.getY(origIdx), vz = pos.getZ(origIdx);
      const nx = norm.getX(origIdx), ny = norm.getY(origIdx), nz = norm.getZ(origIdx);
      const [u, v] = projectUV(chartId, vx, vy, vz);

      const newIdx = outPos.length / 3;
      outPos.push(vx, vy, vz);
      outNorm.push(nx, ny, nz);
      outUV.push(u, v);

      const c3 = origIdx * 3;
      outCol.push(vertexColors[c3], vertexColors[c3 + 1], vertexColors[c3 + 2]);
      splitVertCache.set(key, newIdx);
      return newIdx;
    };

    for (let t = 0; t + 2 < arr.length; t += 3) {
      const ia = arr[t], ib = arr[t + 1], ic = arr[t + 2];
      // Dominant face normal chooses consistent chart for all 3 vertices of triangle
      const fnx = norm.getX(ia) + norm.getX(ib) + norm.getX(ic);
      const fny = norm.getY(ia) + norm.getY(ib) + norm.getY(ic);
      const fnz = norm.getZ(ia) + norm.getZ(ib) + norm.getZ(ic);
      const chart = getChartId(fnx, fny, fnz);

      outIndices.push(
        getSplitVertex(ia, chart),
        getSplitVertex(ib, chart),
        getSplitVertex(ic, chart)
      );
    }

    const outGeo = new THREE.BufferGeometry();
    outGeo.setAttribute('position', new THREE.Float32BufferAttribute(outPos, 3));
    outGeo.setAttribute('normal', new THREE.Float32BufferAttribute(outNorm, 3));
    outGeo.setAttribute('uv', new THREE.Float32BufferAttribute(outUV, 2));
    outGeo.setAttribute('color', new THREE.Float32BufferAttribute(outCol, 3));
    outGeo.setIndex(outIndices);
    outGeo.computeTangents();
    outGeo.computeBoundingBox();
    outGeo.computeBoundingSphere();
    return outGeo;
  }

  // ---------------------------------------------------------------------------
  // 5. Procedural 512x512 PBR Texture Synthesis (Albedo, Normal, Roughness, Metalness)
  // ---------------------------------------------------------------------------
  _generatePBRTextureSet(spec) {
    const size = 512;
    const heightField = new Float32Array(size * size);

    const albedoCanvas = document.createElement('canvas');
    albedoCanvas.width = albedoCanvas.height = size;
    const albedoCtx = albedoCanvas.getContext('2d');
    const albedoImg = albedoCtx.createImageData(size, size);

    const roughCanvas = document.createElement('canvas');
    roughCanvas.width = roughCanvas.height = size;
    const roughCtx = roughCanvas.getContext('2d');
    const roughImg = roughCtx.createImageData(size, size);

    const metalCanvas = document.createElement('canvas');
    metalCanvas.width = metalCanvas.height = size;
    const metalCtx = metalCanvas.getContext('2d');
    const metalImg = metalCtx.createImageData(size, size);

    const wear = spec.wearImperfections;

    for (let y = 0; y < size; y++) {
      const ny = y / size;
      for (let x = 0; x < size; x++) {
        const nx = x / size;
        const idx = y * size + x;
        const p4 = idx * 4;

        // Multi-scale pattern height
        let h = 0.5;
        if (spec.detailPattern === 'cellular_scales') {
          const w = this._worley2DTileable(nx * 14, ny * 14, 14);
          h = 1.0 - Math.min(1, w * 1.45);
        } else if (spec.detailPattern === 'panel_seams') {
          const gx = Math.min((nx * 6) % 1, 1 - ((nx * 6) % 1));
          const gy = Math.min((ny * 6) % 1, 1 - ((ny * 6) % 1));
          const seam = Math.min(gx, gy);
          h = seam < 0.025 ? 0.15 : 0.65 + 0.15 * this._fbm2D(nx * 12, ny * 12);
        } else if (spec.detailPattern === 'anisotropic_grain') {
          const streak = this._fbm2D(nx * 6, ny * 42);
          h = 0.35 + streak * 0.55;
        } else if (spec.detailPattern === 'hammered_pitting') {
          const pits = this._worley2DTileable(nx * 16, ny * 16, 16);
          h = 0.4 + pits * 0.45 + 0.15 * this._fbm2D(nx * 20, ny * 20);
        } else if (spec.detailPattern === 'organic_pores') {
          const pores = this._worley2DTileable(nx * 22, ny * 22, 22);
          h = 0.45 + Math.min(1, pores * 1.3) * 0.35 + 0.2 * this._fbm2D(nx * 14, ny * 14);
        } else {
          h = 0.5 + 0.06 * this._fbm2D(nx * 10, ny * 10);
        }

        // Add subtle micro-scratch imperfections
        if (wear > 0.05) {
          const scratch = Math.abs(Math.sin((nx * 19 + ny * 31) * 3.14159 + this._fbm2D(nx * 18, ny * 18) * 6.0));
          if (scratch > 0.985) {
            h -= 0.18 * wear;
          }
        }

        h = THREE.MathUtils.clamp(h, 0, 1);
        heightField[idx] = h;

        // Neutral micro-albedo multiplier centered near 0.92 so vertexColors shine faithfully
        const microShade = 0.80 + h * 0.26;
        const val = Math.round(THREE.MathUtils.clamp(microShade * 255, 0, 255));
        albedoImg.data[p4] = val;
        albedoImg.data[p4 + 1] = val;
        albedoImg.data[p4 + 2] = val;
        albedoImg.data[p4 + 3] = 255;

        // Roughness map: crevices rougher, raised ridges smoother
        const roughMod = THREE.MathUtils.clamp(0.75 + (1 - h) * 0.45 + (wear * 0.12 * (this._fbm2D(nx * 28, ny * 28) - 0.5)), 0.2, 1.0);
        const rByte = Math.round(roughMod * 255);
        roughImg.data[p4] = rByte;
        roughImg.data[p4 + 1] = rByte;
        roughImg.data[p4 + 2] = rByte;
        roughImg.data[p4 + 3] = 255;

        // Metalness map: scratches expose slightly brighter metal on painted metal
        const mMod = spec.metalnessBase > 0.1
          ? THREE.MathUtils.clamp(0.85 + (1 - h) * 0.15, 0.4, 1.0)
          : 1.0;
        const mByte = Math.round(mMod * 255);
        metalImg.data[p4] = mByte;
        metalImg.data[p4 + 1] = mByte;
        metalImg.data[p4 + 2] = mByte;
        metalImg.data[p4 + 3] = 255;
      }
    }

    albedoCtx.putImageData(albedoImg, 0, 0);
    roughCtx.putImageData(roughImg, 0, 0);
    metalCtx.putImageData(metalImg, 0, 0);

    // Derive Tangent-Space Normal Map via 3x3 Sobel Filter on heightField
    const normalCanvas = document.createElement('canvas');
    normalCanvas.width = normalCanvas.height = size;
    const normalCtx = normalCanvas.getContext('2d');
    const normalImg = normalCtx.createImageData(size, size);
    const strength = 3.2;

    const sampleH = (x, y) => {
      const wx = ((x % size) + size) % size;
      const wy = ((y % size) + size) % size;
      return heightField[wy * size + wx];
    };

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const tl = sampleH(x - 1, y - 1);
        const t  = sampleH(x,     y - 1);
        const tr = sampleH(x + 1, y - 1);
        const l  = sampleH(x - 1, y);
        const r  = sampleH(x + 1, y);
        const bl = sampleH(x - 1, y + 1);
        const b  = sampleH(x,     y + 1);
        const br = sampleH(x + 1, y + 1);

        const dX = (tr + 2 * r + br) - (tl + 2 * l + bl);
        const dY = (bl + 2 * b + br) - (tl + 2 * t + tr);
        const nx = -dX * strength;
        const ny = -dY * strength;
        const nz = 1.0;
        const invLen = 1 / Math.hypot(nx, ny, nz);

        const p4 = (y * size + x) * 4;
        normalImg.data[p4]     = Math.round(((nx * invLen) * 0.5 + 0.5) * 255);
        normalImg.data[p4 + 1] = Math.round(((ny * invLen) * 0.5 + 0.5) * 255);
        normalImg.data[p4 + 2] = Math.round(((nz * invLen) * 0.5 + 0.5) * 255);
        normalImg.data[p4 + 3] = 255;
      }
    }
    normalCtx.putImageData(normalImg, 0, 0);

    const makeTex = (canvas, isColor = false) => {
      const tex = new THREE.CanvasTexture(canvas);
      tex.wrapS = THREE.RepeatWrapping;
      tex.wrapT = THREE.RepeatWrapping;
      if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
      tex.needsUpdate = true;
      return tex;
    };

    return {
      map: makeTex(albedoCanvas, true),
      normalMap: makeTex(normalCanvas, false),
      roughnessMap: makeTex(roughCanvas, false),
      metalnessMap: makeTex(metalCanvas, false)
    };
  }

  // ---------------------------------------------------------------------------
  // 6. Validation Gate
  // ---------------------------------------------------------------------------
  _validateRefinedAsset(asset) {
    const errors = [];
    const warnings = [];

    for (const part of asset.parts) {
      const geo = part.geometry;
      const pos = geo.getAttribute('position');
      const norm = geo.getAttribute('normal');
      const uv = geo.getAttribute('uv');
      const tangent = geo.getAttribute('tangent');
      const mat = part.mesh.material;

      if (!pos || !norm || !uv) {
        errors.push(`Refined part "${part.name}" is missing required attributes (position/normal/uv).`);
        continue;
      }
      if (!tangent) {
        warnings.push(`Part "${part.name}" lacks tangent attribute.`);
      }

      // Sample-check UV bounds & NaNs
      const stride = Math.max(1, Math.floor(uv.count / 200));
      for (let i = 0; i < uv.count; i += stride) {
        const u = uv.getX(i), v = uv.getY(i);
        if (!Number.isFinite(u) || !Number.isFinite(v) || u < -0.01 || u > 1.01 || v < -0.01 || v > 1.01) {
          errors.push(`Part "${part.name}" has invalid UV coordinates (${u}, ${v}).`);
          break;
        }
        const nx = norm.getX(i), ny = norm.getY(i), nz = norm.getZ(i);
        if (!Number.isFinite(nx) || !Number.isFinite(ny) || !Number.isFinite(nz)) {
          errors.push(`Part "${part.name}" contains NaN normals.`);
          break;
        }
      }

      if (!mat || !mat.map || !mat.normalMap || !mat.roughnessMap) {
        errors.push(`Part "${part.name}" failed PBR texture generation.`);
      }
    }

    return { valid: errors.length === 0, errors, warnings };
  }

  // ---------------------------------------------------------------------------
  // Deterministic 2D/3D Noise Primitives (No External Libs)
  // ---------------------------------------------------------------------------
  _hash3(ix, iy, iz) {
    let n = Math.sin(ix * 127.1 + iy * 311.7 + iz * 74.7) * 43758.5453123;
    return n - Math.floor(n);
  }

  _noise3D(x, y, z) {
    const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
    const fx = x - ix, fy = y - iy, fz = z - iz;
    const ux = fx * fx * (3 - 2 * fx);
    const uy = fy * fy * (3 - 2 * fy);
    const uz = fz * fz * (3 - 2 * fz);

    const n000 = this._hash3(ix, iy, iz);
    const n100 = this._hash3(ix + 1, iy, iz);
    const n010 = this._hash3(ix, iy + 1, iz);
    const n110 = this._hash3(ix + 1, iy + 1, iz);
    const n001 = this._hash3(ix, iy, iz + 1);
    const n101 = this._hash3(ix + 1, iy, iz + 1);
    const n011 = this._hash3(ix, iy + 1, iz + 1);
    const n111 = this._hash3(ix + 1, iy + 1, iz + 1);

    const nx00 = n000 + (n100 - n000) * ux;
    const nx10 = n010 + (n110 - n010) * ux;
    const nx01 = n001 + (n101 - n001) * ux;
    const nx11 = n011 + (n111 - n011) * ux;
    const nxy0 = nx00 + (nx10 - nx00) * uy;
    const nxy1 = nx01 + (nx11 - nx01) * uy;
    return nxy0 + (nxy1 - nxy0) * uz;
  }

  _fbm3D(x, y, z) {
    let val = 0, amp = 0.5, freq = 1;
    for (let o = 0; o < 4; o++) {
      val += amp * this._noise3D(x * freq, y * freq, z * freq);
      freq *= 2.03;
      amp *= 0.5;
    }
    return val;
  }

  _worley3D(x, y, z) {
    const ix = Math.floor(x), iy = Math.floor(y), iz = Math.floor(z);
    let minD2 = 9.0;
    for (let dz = -1; dz <= 1; dz++) {
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const cx = ix + dx, cy = iy + dy, cz = iz + dz;
          const px = cx + this._hash3(cx, cy, cz);
          const py = cy + this._hash3(cx + 17, cy + 31, cz + 7);
          const pz = cz + this._hash3(cx + 53, cy + 11, cz + 43);
          const d2 = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2;
          if (d2 < minD2) minD2 = d2;
        }
      }
    }
    return Math.sqrt(minD2);
  }

  _hash2(ix, iy) {
    const n = Math.sin(ix * 127.1 + iy * 311.7) * 43758.5453123;
    return n - Math.floor(n);
  }

  _fbm2D(x, y) {
    let val = 0, amp = 0.5, freq = 1;
    for (let o = 0; o < 4; o++) {
      const sx = x * freq, sy = y * freq;
      const ix = Math.floor(sx), iy = Math.floor(sy);
      const fx = sx - ix, fy = sy - iy;
      const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
      const a = this._hash2(ix, iy), b = this._hash2(ix + 1, iy);
      const c = this._hash2(ix, iy + 1), d = this._hash2(ix + 1, iy + 1);
      const n = a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
      val += amp * n;
      freq *= 2.02;
      amp *= 0.5;
    }
    return val;
  }

  _worley2DTileable(x, y, period) {
    const ix = Math.floor(x), iy = Math.floor(y);
    let minD2 = 9.0;
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const cx = ((ix + dx) % period + period) % period;
        const cy = ((iy + dy) % period + period) % period;
        const ox = ix + dx + this._hash2(cx, cy);
        const oy = iy + dy + this._hash2(cx + 29, cy + 71);
        const d2 = (ox - x) ** 2 + (oy - y) ** 2;
        if (d2 < minD2) minD2 = d2;
      }
    }
    return Math.sqrt(minD2);
  }
}
import * as THREE from 'three';

const yieldXR = () => new Promise(resolve => setTimeout(resolve, 0));

/**
 * RefiningEngine (Stage 3 — Refinement)
 * ---------------------------------------
 * Projects outer stroke colors and interior detail strokes cleanly onto
 * matching Front/Back UV textures (Albedo, Sobel Normal Relief, Roughness)
 * with zero random vertex noise so silhouettes remain sharp and realistic.
 */
export class RefiningEngine {
  constructor() {
    this.stage = 3;
    this.stageName = 'Refinement';
  }

  async process(input, context = {}) {
    const warnings = [];
    const errors = [];
    const onProgress = context.onProgress || (() => {});

    try {
      const { asset, blueprint } = input || {};
      if (!asset || !Array.isArray(asset.parts) || asset.parts.length === 0) {
        errors.push('Invalid ReconstructedAsset supplied to RefiningEngine.');
        return this._fail(errors, warnings);
      }

      onProgress(0.15, 'Stage 3/5 — Synthesizing Front/Back UV color & relief maps...');
      const pca = blueprint.principalAxes;
      const interiorStrokes = blueprint.interiorStrokes || [];
      const isHardBevel = blueprint.inflationMode === 'hard_bevel';

      let materialsBuilt = 0;
      let totalVertices = 0;
      let totalTriangles = 0;

      for (let i = 0; i < asset.parts.length; i++) {
        const part = asset.parts[i];
        onProgress(
          0.25 + (i / asset.parts.length) * 0.62,
          `Stage 3/5 — Refining "${part.name}" materials & relief...`
        );

        const geo = part.geometry;
        geo.computeVertexNormals();
        if (geo.getIndex() && geo.getAttribute('uv')) {
          geo.computeTangents();
          this._sanitizeTangents(geo);
        }

        const primaryColor = part.componentRef?.color || '#38bdf8';
        const partStrokes = part.componentRef?.strokes || [];
        const isMainBody = part.id === 'main_body';

        const maps = this._synthesizeProjectedPBRMaps({
          primaryColor,
          outerStrokes: partStrokes,
          interiorStrokes: isMainBody ? interiorStrokes : [],
          planeScale: pca?.planeSpan?.scale || 1.0,
          isHardBevel
        });

        const pbrMat = new THREE.MeshPhysicalMaterial({
          color: new THREE.Color(0xffffff),
          map: maps.map,
          normalMap: maps.normalMap,
          normalScale: new THREE.Vector2(0.85, 0.85),
          roughnessMap: maps.roughnessMap,
          roughness: isHardBevel ? 0.34 : 0.46,
          metalness: isHardBevel ? 0.14 : 0.04,
          clearcoat: isHardBevel ? 0.42 : 0.18,
          clearcoatRoughness: 0.18
        });

        if (part.mesh.material) part.mesh.material.dispose();
        part.mesh.material = pbrMat;
        part.materialSpec = {
          materialType: isHardBevel ? 'painted_hard_surface' : 'smooth_sculpt',
          primaryHex: primaryColor
        };

        part.bounds = geo.boundingBox ? geo.boundingBox.clone() : new THREE.Box3().setFromObject(part.mesh);
        totalVertices += part.vertexCount;
        totalTriangles += part.triangleCount;
        materialsBuilt++;
        await yieldXR();
      }

      asset.totalVertices = totalVertices;
      asset.totalTriangles = totalTriangles;

      onProgress(0.92, 'Stage 3/5 — Validating UVs, tangents & PBR maps...');
      const validation = this._validateRefinedAsset(asset);
      warnings.push(...validation.warnings);
      if (!validation.valid) {
        errors.push(...validation.errors);
        return this._fail(errors, warnings);
      }

      onProgress(1.0, 'Stage 3/5 — Clean PBR & interior detail projection complete.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: asset,
        metrics: {
          totalVertices,
          totalTriangles,
          materialsBuilt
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
  // Projected Front/Back Albedo + Interior Relief Heightmap -> Sobel Normal & Roughness
  // ---------------------------------------------------------------------------
  _synthesizeProjectedPBRMaps({ primaryColor, outerStrokes, interiorStrokes, planeScale, isHardBevel }) {
    // 512 x 256 atlas: Left half [0..256] = Front (+Z with interior details),
    // Right half [256..512] = Back (-Z & 3D limbs clean body finish)
    const W = 512;
    const H = 256;
    const halfW = 256;

    const albedoCanvas = document.createElement('canvas');
    albedoCanvas.width = W;
    albedoCanvas.height = H;
    const aCtx = albedoCanvas.getContext('2d');

    const reliefCanvas = document.createElement('canvas');
    reliefCanvas.width = W;
    reliefCanvas.height = H;
    const rCtx = reliefCanvas.getContext('2d');

    const roughCanvas = document.createElement('canvas');
    roughCanvas.width = W;
    roughCanvas.height = H;
    const gCtx = roughCanvas.getContext('2d');

    const baseCol = new THREE.Color(primaryColor);
    const baseHex = `#${baseCol.getHexString()}`;
    const slightlyDarker = baseCol.clone().multiplyScalar(0.92);
    const backHex = `#${slightlyDarker.getHexString()}`;

    // 1. Base fills for Front & Back halves
    const frontGrad = aCtx.createLinearGradient(0, 0, 0, H);
    frontGrad.addColorStop(0, `#${baseCol.clone().lerp(new THREE.Color(0xffffff), 0.08).getHexString()}`);
    frontGrad.addColorStop(1, `#${baseCol.clone().multiplyScalar(0.9).getHexString()}`);
    aCtx.fillStyle = frontGrad;
    aCtx.fillRect(0, 0, halfW, H);

    aCtx.fillStyle = backHex;
    aCtx.fillRect(halfW, 0, halfW, H);

    // Neutral base relief (128 = flat) and base roughness
    rCtx.fillStyle = 'rgb(128,128,128)';
    rCtx.fillRect(0, 0, W, H);

    const baseRoughByte = isHardBevel ? 150 : 195;
    gCtx.fillStyle = `rgb(${baseRoughByte},${baseRoughByte},${baseRoughByte})`;
    gCtx.fillRect(0, 0, W, H);

    // Coordinate mapper matching reconstruction.js UV mapping:
    // Front u_tex = 0.02 + u * 0.46, v_tex = 0.02 + v * 0.96 (with Canvas flipY = true)
    const toFrontPx = (u, v) => ({
      x: (0.02 + u * 0.46) * W,
      y: (1.0 - (0.02 + v * 0.96)) * H
    });
    const toBackPx = (u, v) => ({
      x: (0.52 + u * 0.46) * W,
      y: (1.0 - (0.02 + v * 0.96)) * H
    });

    const drawStrokePath = (ctx, stroke, mapper, lineWidthMul = 1.0) => {
      const uvs = stroke.uvPoints || [];
      if (uvs.length < 2) return;
      const lw = THREE.MathUtils.clamp((stroke.radius || 0.016) * planeScale * H * 1.15 * lineWidthMul, 3.0, 18.0);
      ctx.lineWidth = lw;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.beginPath();
      const p0 = mapper(uvs[0].u, uvs[0].v);
      ctx.moveTo(p0.x, p0.y);
      for (let i = 1; i < uvs.length; i++) {
        const p = mapper(uvs[i].u, uvs[i].v);
        ctx.lineTo(p.x, p.y);
      }
      if (stroke.closedLoop) ctx.closePath();
    };

    // 2. Paint outer silhouette stroke colors onto Front & Back borders
    for (const s of outerStrokes) {
      aCtx.strokeStyle = s.color || baseHex;
      drawStrokePath(aCtx, s, toFrontPx, 1.35);
      aCtx.stroke();

      drawStrokePath(aCtx, s, toBackPx, 1.35);
      aCtx.stroke();
    }

    // 3. Paint Interior Detail Strokes cleanly onto Front UV half + Relief + Gloss
    for (const s of interiorStrokes) {
      const col = s.color || '#111827';
      aCtx.strokeStyle = col;
      aCtx.fillStyle = col;
      drawStrokePath(aCtx, s, toFrontPx, 1.0);
      if (s.closedLoop) {
        aCtx.fill();
      }
      aCtx.stroke();

      // Emboss/recess relief on Normal Heightmap
      rCtx.strokeStyle = 'rgb(215,215,215)';
      rCtx.fillStyle = 'rgb(185,185,185)';
      drawStrokePath(rCtx, s, toFrontPx, 1.05);
      if (s.closedLoop) {
        // Large closed regions (screens/windows) slightly recessed; small ones (buttons/eyes) raised
        const area = s.planeBounds?.area || 0;
        rCtx.fillStyle = area > 0.04 ? 'rgb(96,96,96)' : 'rgb(210,210,210)';
        rCtx.fill();
      }
      rCtx.stroke();

      // Give interior details (screens, eyes, buttons) a crisp glossy finish
      gCtx.strokeStyle = 'rgb(68,68,68)';
      gCtx.fillStyle = 'rgb(52,52,52)';
      drawStrokePath(gCtx, s, toFrontPx, 1.0);
      if (s.closedLoop) gCtx.fill();
      gCtx.stroke();
    }

    // 4. Derive smooth Sobel Normal Map from reliefCanvas
    const rData = rCtx.getImageData(0, 0, W, H).data;
    const heightField = new Float32Array(W * H);
    for (let i = 0; i < W * H; i++) {
      heightField[i] = rData[i * 4] / 255;
    }

    // One gentle 3x3 blur pass on heightField so normal edges slope smoothly
    const blurred = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        if (x === 0 || x === W - 1 || y === 0 || y === H - 1) {
          blurred[y * W + x] = heightField[y * W + x];
          continue;
        }
        const i = y * W + x;
        blurred[i] = (
          heightField[i] * 4 +
          (heightField[i - 1] + heightField[i + 1] + heightField[i - W] + heightField[i + W]) * 2 +
          (heightField[i - W - 1] + heightField[i - W + 1] + heightField[i + W - 1] + heightField[i + W + 1])
        ) / 16;
      }
    }

    const normalCanvas = document.createElement('canvas');
    normalCanvas.width = W;
    normalCanvas.height = H;
    const nCtx = normalCanvas.getContext('2d');
    const nImg = nCtx.createImageData(W, H);
    const strength = 3.0;

    const sampleH = (x, y) => {
      const cx = Math.max(0, Math.min(W - 1, x));
      const cy = Math.max(0, Math.min(H - 1, y));
      return blurred[cy * W + cx];
    };

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const tl = sampleH(x - 1, y - 1), t = sampleH(x, y - 1), tr = sampleH(x + 1, y - 1);
        const l = sampleH(x - 1, y), r = sampleH(x + 1, y);
        const bl = sampleH(x - 1, y + 1), b = sampleH(x, y + 1), br = sampleH(x + 1, y + 1);

        const dX = (tr + 2 * r + br) - (tl + 2 * l + bl);
        const dY = (bl + 2 * b + br) - (tl + 2 * t + tr);
        const nx = -dX * strength, ny = -dY * strength, nz = 1.0;
        const invLen = 1 / Math.hypot(nx, ny, nz);

        const p4 = (y * W + x) * 4;
        nImg.data[p4]     = Math.round(((nx * invLen) * 0.5 + 0.5) * 255);
        nImg.data[p4 + 1] = Math.round(((ny * invLen) * 0.5 + 0.5) * 255);
        nImg.data[p4 + 2] = Math.round(((nz * invLen) * 0.5 + 0.5) * 255);
        nImg.data[p4 + 3] = 255;
      }
    }
    nCtx.putImageData(nImg, 0, 0);

    const makeTex = (canvas, isColor = false) => {
      const tex = new THREE.CanvasTexture(canvas);
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
      tex.needsUpdate = true;
      return tex;
    };

    return {
      map: makeTex(albedoCanvas, true),
      normalMap: makeTex(normalCanvas, false),
      roughnessMap: makeTex(roughCanvas, false)
    };
  }

  _sanitizeTangents(geo) {
    const tan = geo.getAttribute('tangent');
    if (!tan) return;
    for (let i = 0; i < tan.count; i++) {
      if (!Number.isFinite(tan.getX(i)) || !Number.isFinite(tan.getY(i)) || !Number.isFinite(tan.getZ(i))) {
        tan.setXYZW(i, 1, 0, 0, 1);
      }
    }
    tan.needsUpdate = true;
  }

  _validateRefinedAsset(asset) {
    const errors = [], warnings = [];
    for (const part of asset.parts) {
      const geo = part.geometry, pos = geo.getAttribute('position'), norm = geo.getAttribute('normal'), uv = geo.getAttribute('uv');
      const mat = part.mesh.material;
      if (!pos || !norm || !uv) {
        errors.push(`Refined part "${part.name}" is missing position/normal/uv.`);
        continue;
      }
      const stride = Math.max(1, Math.floor(uv.count / 200));
      for (let i = 0; i < uv.count; i += stride) {
        const u = uv.getX(i), v = uv.getY(i);
        if (!Number.isFinite(u) || !Number.isFinite(v)) {
          errors.push(`Part "${part.name}" has NaN UVs.`);
          break;
        }
      }
      if (!mat || !mat.map || !mat.normalMap || !mat.roughnessMap) {
        errors.push(`Part "${part.name}" failed PBR map synthesis.`);
      }
    }
    return { valid: errors.length === 0, errors, warnings };
  }
}
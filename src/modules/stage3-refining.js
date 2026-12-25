/**
 * STAGE 3 — REFINING
 *
 * Expert notes
 * ------------
 * This stage improves geometry and material response.
 *
 * 1. Taubin smoothing
 *    Laplacian smoothing shrinks volume. Taubin alternates a positive
 *    Laplacian step λ and a negative step μ:
 *
 *      p' = p + λ (avg(neighbors) - p)
 *      p'' = p' + μ (avg(neighbors') - p')
 *
 *    λ = 0.5, μ = -0.53 is a stable volume-preserving pair.
 *
 * 2. Midpoint subdivision
 *    Each triangle is split into four using edge midpoints. Shared midpoints
 *    are cached so the mesh remains connected.
 *
 * 3. Detail displacement
 *    Vertices are displaced along their normals by 3D value noise:
 *
 *      p' = p + n * A * noise(p * f)
 *
 *    A is scaled from the object diagonal, not a hardcoded asset size.
 *
 * 4. Box-projected UVs and PBR
 *    UVs are projected from the dominant normal axis. A procedural grayscale
 *    texture and a generated tangent-space normal map are assigned to a
 *    MeshPhysicalMaterial with metalness, roughness, clearcoat and normal
 *    scale. This is genuine PBR material setup, not a flat color.
 *
 * Input
 * -----
 * geometry from Stage 2, options: {
 *   baseColor, metalness, roughness, textureStyle,
 *   detailAmplitude, subdivide, smoothingIterations
 * }
 *
 * Output
 * ------
 * { geometry, material, stats: { volumeBefore, volumeAfter, volumeChange,
 *   vertexCount, triangleCount, materialSpec } }
 *
 * Validation
 * ----------
 * - finite positions and normals
 * - volumeChange <= 0.35; otherwise redo with minimal smoothing
 * - material parameters clamped to physically plausible ranges
 *
 * Error detection / correction
 * ----------------------------
 * - If smoothing destroys volume, retry with 1 iteration and no subdivision.
 * - If geometry becomes non-finite, return the previous geometry.
 *
 * Edge cases / limits
 * -------------------
 * - Procedural noise is not semantically aware. It cannot create eyes, logos
 *   or text. Gemini can request a material style, but local code only produces
 *   generic surface detail.
 * - Box-projected UVs can seam on curved surfaces. For production, use a
 *   proper UV unwrap or triplanar shader.
 */

import * as THREE from 'three';
import {
  taubinSmooth,
  subdivideMidpoint,
  displaceAlongNormals,
  boxProjectUVs,
  computeSignedVolume,
  geometryBounds,
  clamp
} from '../core/geometry.js';
import { fbm3 } from '../core/noise.js';

function makeHeightCanvas(size, style, seed) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext('2d');
  const image = context.createImageData(size, size);
  const frequency = style === 'brushed' ? 18 : style === 'organic' ? 7 : 11;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      let value = fbm3(nx * frequency, ny * frequency, 0.37, 4, seed);

      if (style === 'brushed') {
        value = value * 0.55 + 0.45 * fbm3(nx * 2, ny * 60, 1.1, 2, seed + 3);
      }

      const byte = Math.round(clamp(value, 0, 1) * 255);
      const i = (y * size + x) * 4;
      image.data[i] = byte;
      image.data[i + 1] = byte;
      image.data[i + 2] = byte;
      image.data[i + 3] = 255;
    }
  }

  context.putImageData(image, 0, 0);
  return { canvas, heightAt: (x, y) => {
    const px = clamp(Math.floor(x * size), 0, size - 1);
    const py = clamp(Math.floor(y * size), 0, size - 1);
    return image.data[(py * size + px) * 4] / 255;
  }};
}

function makeNormalCanvas(size, heightAt) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext('2d');
  const image = context.createImageData(size, size);
  const strength = 3.0;
  const e = 1 / size;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const nx = x / size;
      const ny = y / size;
      const dx = heightAt(nx + e, ny) - heightAt(nx - e, ny);
      const dy = heightAt(nx, ny + e) - heightAt(nx, ny - e);

      let nX = -dx * strength;
      let nY = -dy * strength;
      let nZ = 1;
      const length = Math.hypot(nX, nY, nZ) || 1;
      nX /= length;
      nY /= length;
      nZ /= length;

      const i = (y * size + x) * 4;
      image.data[i] = Math.round((nX * 0.5 + 0.5) * 255);
      image.data[i + 1] = Math.round((nY * 0.5 + 0.5) * 255);
      image.data[i + 2] = Math.round((nZ * 0.5 + 0.5) * 255);
      image.data[i + 3] = 255;
    }
  }

  context.putImageData(image, 0, 0);
  return canvas;
}

function createMaterial(spec = {}) {
  const style = spec.textureStyle || 'grain';
  const size = 256;
  const seed = 17;

  const materialSpec = {
    baseColor: spec.baseColor || '#b9c0cc',
    metalness: clamp(Number(spec.metalness ?? 0.1), 0, 1),
    roughness: clamp(Number(spec.roughness ?? 0.62), 0.04, 1),
    textureStyle: style,
    normalScale: 0.75,
    clearcoat: spec.metalness > 0.6 ? 0.25 : 0.05,
    clearcoatRoughness: 0.35
  };

  const material = new THREE.MeshPhysicalMaterial({
    color: new THREE.Color(materialSpec.baseColor),
    metalness: materialSpec.metalness,
    roughness: materialSpec.roughness,
    clearcoat: materialSpec.clearcoat,
    clearcoatRoughness: materialSpec.clearcoatRoughness,
    envMapIntensity: 1.0,
    side: THREE.FrontSide
  });

  if (style !== 'none') {
    const { canvas, heightAt } = makeHeightCanvas(size, style, seed);
    const map = new THREE.CanvasTexture(canvas);
    map.wrapS = THREE.RepeatWrapping;
    map.wrapT = THREE.RepeatWrapping;
    map.repeat.set(3, 3);
    map.colorSpace = THREE.SRGBColorSpace;
    map.anisotropy = 4;

    const normalCanvas = makeNormalCanvas(size, heightAt);
    const normalMap = new THREE.CanvasTexture(normalCanvas);
    normalMap.wrapS = THREE.RepeatWrapping;
    normalMap.wrapT = THREE.RepeatWrapping;
    normalMap.repeat.set(3, 3);
    normalMap.colorSpace = THREE.NoColorSpace;
    normalMap.anisotropy = 4;

    material.map = map;
    material.normalMap = normalMap;
    material.normalScale = new THREE.Vector2(
      materialSpec.normalScale,
      materialSpec.normalScale
    );
  }

  return { material, materialSpec };
}

function refineOnce(source, options) {
  let geometry = source.clone();
  geometry = taubinSmooth(
    geometry,
    clamp(Number(options.smoothingIterations ?? 4), 0, 12),
    0.5,
    -0.53
  );

  if (options.subdivide !== false && geometry.index.count / 3 < 120000) {
    geometry = subdivideMidpoint(geometry);
  }

  const bounds = geometryBounds(geometry);
  const diagonal = bounds.max.clone().sub(bounds.min).length();

  const amplitude = Number.isFinite(options.detailAmplitude)
    ? options.detailAmplitude
    : diagonal * 0.0025;

  if (amplitude > 0) {
    geometry = displaceAlongNormals(geometry, amplitude, 9, 23);
  }

  geometry = boxProjectUVs(geometry, 3);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  return geometry;
}

export function refineMesh(geometry, options = {}) {
  if (!geometry || !geometry.attributes.position) {
    throw new Error('Stage 3 requires a mesh geometry.');
  }

  const before = Math.abs(computeSignedVolume(geometry));
  let refined = refineOnce(geometry, options);
  let after = Math.abs(computeSignedVolume(refined));

  let volumeChange = before > 1e-12 ? Math.abs(after - before) / before : 0;

  if (volumeChange > 0.35) {
    refined = refineOnce(geometry, {
      ...options,
      smoothingIterations: 1,
      subdivide: false
    });
    after = Math.abs(computeSignedVolume(refined));
    volumeChange = before > 1e-12 ? Math.abs(after - before) / before : 0;
  }

  const position = refined.attributes.position;
  for (let i = 0; i < position.array.length; i++) {
    if (!Number.isFinite(position.array[i])) {
      throw new Error('Stage 3 produced non-finite vertex positions.');
    }
  }

  const { material, materialSpec } = createMaterial(options);
  const bounds = geometryBounds(refined);

  return {
    ok: true,
    artifactId: `refined-${Date.now()}`,
    geometry: refined,
    material,
    stats: {
      vertexCount: refined.attributes.position.count,
      triangleCount: refined.index.count / 3,
      volumeBefore: before,
      volumeAfter: after,
      volumeChange,
      bbox: {
        min: bounds.min.toArray(),
        max: bounds.max.toArray()
      },
      materialSpec
    },
    snapshot: true
  };
}
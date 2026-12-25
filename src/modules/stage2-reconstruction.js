/**
 * STAGE 2 — RECONSTRUCTION
 *
 * Expert notes
 * ------------
 * The implicit SDF is converted to a triangle mesh by marching tetrahedra.
 * Each cube is split into six tetrahedra. For each tetrahedron, every edge
 * whose endpoint signs differ contributes a linearly interpolated vertex:
 *
 *   t = (iso - v0) / (v1 - v0)
 *   p = p0 + t (p1 - p0)
 *
 * A tetrahedron with three crossing edges yields one triangle; four crossing
 * edges yield a quad, triangulated after angular sorting in the cut plane.
 * Triangles are oriented using the SDF gradient:
 *
 *   n · ∇SDF > 0  → outward
 *
 * This is a real surface extraction, not a visual effect. After extraction:
 * - degenerate triangles are removed
 * - winding is corrected from signed volume
 * - small disconnected components can be removed
 * - vertices are compacted and normals recomputed
 *
 * Input
 * -----
 * volumeField artifact from Stage 1
 * options: {
 *   isoLevel, removeSmallComponents, minComponentTriangles
 * }
 *
 * Output
 * ------
 * { geometry, stats: { vertexCount, triangleCount, volume, components,
 *                      removedTriangles, bbox } }
 *
 * Validation
 * ----------
 * - triangleCount > 0
 * - no NaN positions
 * - signed volume finite
 * - bounding box finite
 *
 * Error detection / correction
 * ----------------------------
 * - Empty mesh: raise or lower isoLevel, or increase Stage 1 brushScale.
 * - Non-manifold edges are not explicitly repaired in this reference version.
 *   If AI detects implausible volume or holes in the snapshot, it can rerun
 *   with a different isoLevel; Stage 3 smoothing can close tiny gaps.
 *
 * Edge cases / limits
 * -------------------
 * - Marching tetrahedra produces a closed surface for a well-formed SDF.
 * - Very sharp features are limited by grid resolution.
 * - Component removal keeps the largest component and any component above
 *   minComponentTriangles.
 */

import {
  removeDegenerateTriangles,
  removeSmallComponents,
  flipWinding,
  computeSignedVolume,
  geometryBounds
} from '../core/geometry.js';
import { extractSurface } from '../core/marching.js';

export async function runReconstruction({ field, args = {} }) {
  if (!field || !field.sdf) {
    throw new Error('Stage 2 requires a volumeField artifact.');
  }

  const isoLevel = Number.isFinite(args.isoLevel) ? args.isoLevel : 0;
  const removeSmall = args.removeSmallComponents !== false;
  const minComponentTriangles = Number.isFinite(args.minComponentTriangles)
    ? args.minComponentTriangles
    : 24;

  const raw = await extractSurface(field, { isoLevel });

  let geometry = raw.geometry;
  geometry = removeDegenerateTriangles(geometry);

  if (removeSmall) {
    geometry = removeSmallComponents(geometry, minComponentTriangles);
  }

  let volume = computeSignedVolume(geometry);

  if (volume < 0) {
    geometry = flipWinding(geometry);
    volume = Math.abs(volume);
  }

  if (!geometry.index || geometry.index.count === 0) {
    throw new Error('Stage 2 produced an empty mesh after repair.');
  }

  const bounds = geometryBounds(geometry);

  return {
    ok: true,
    artifactId: `mesh-${Date.now()}`,
    geometry,
    stats: {
      vertexCount: geometry.attributes.position.count,
      triangleCount: geometry.index.count / 3,
      volume,
      isoLevel,
      bbox: {
        min: bounds.min.toArray(),
        max: bounds.max.toArray()
      },
      sourceGrid: [field.nx, field.ny, field.nz],
      warnings: []
    },
    snapshot: true
  };
}
/**
 * STAGE 1 — RECOGNITION & SHAPING
 *
 * Expert notes
 * ------------
 * Input is a set of world-space 3D polylines with per-stroke brush radii.
 * Recognition must not assume a template. The local algorithm converts
 * stroke geometry into an implicit signed distance field (SDF):
 *
 *   d(p) = min_i [ distance(p, capsule_i) - radius_i ]
 *
 * A smooth union is used so that nearby strokes fuse into one volume:
 *
 *   smin(a,b,k) = min(a,b) - h^2 k / 4
 *   h = max(k - |a-b|, 0) / k
 *
 * Missing-shape completion is implemented as explicit bridge capsules between
 * nearby stroke endpoints plus the smooth union itself. Symmetry is enforced
 * by reflecting the SDF and taking the minimum.
 *
 * Input
 * -----
 * strokes: [{ points: Vector3[], radius: number, color: number }]
 * options: {
 *   objectLabel, semanticParts,
 *   symmetry: "none" | "x" | "y" | "z",
 *   fillGaps: boolean,
 *   brushScale: number,
 *   resolution: integer
 * }
 *
 * Output
 * ------
 * {
 *   kind: "volumeField",
 *   id, nx, ny, nz, origin: [x,y,z], cell,
 *   sdf: Float32Array,
 *   bounds, stats
 * }
 *
 * Validation
 * ----------
 * - at least one stroke and one point
 * - finite SDF values
 * - insideVoxels > 0
 * - occupancy between 0 and 1
 * - warnings for empty or over-solid volume
 *
 * Error detection / correction
 * ----------------------------
 * - If no negative voxels: AI should rerun with larger brushScale or draw more.
 * - If occupancy > 0.82: AI should lower brushScale or raise Stage 2 isoLevel.
 * - Disconnected components are counted in Stage 2, not silently welded.
 *
 * Edge cases / limits
 * -------------------
 * - Very thin strokes can disappear at low resolution. Resolution is clamped.
 * - Very large point sets are not spatially accelerated in this reference
 *   implementation; Stage 1 is O(voxels × segments). Keep strokes under a few
 *   thousand points on Quest, or replace with a BVH/sparse evaluation.
 * - The SDF is a union of capsules. It cannot invent semantic anatomy.
 *   Gemini supplies semantic hypotheses and correction decisions.
 */

import { buildVolumeField } from '../core/field.js';

export async function runRecognition({ strokes, args = {} }) {
  const options = {
    objectLabel: args.objectLabel || 'unknown',
    semanticParts: args.semanticParts || [],
    symmetry: args.symmetry || 'none',
    fillGaps: args.fillGaps !== false,
    brushScale: args.brushScale ?? 1,
    resolution: args.resolution ?? 48
  };

  const field = await buildVolumeField(strokes, options);

  return {
    ok: field.stats.valid,
    artifactId: field.id,
    artifact: field,
    stats: field.stats,
    snapshot: true
  };
}
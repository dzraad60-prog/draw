import * as THREE from 'three';
import { clamp } from './geometry.js';

const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

const TETRAHEDRA = [
  [0, 5, 1, 6],
  [0, 1, 2, 6],
  [0, 2, 3, 6],
  [0, 3, 7, 6],
  [0, 7, 4, 6],
  [0, 4, 5, 6]
];

const TETRA_EDGES = [
  [0, 1], [0, 2], [0, 3],
  [1, 2], [1, 3], [2, 3]
];

function gridPoint(bit, x, y, z) {
  return new THREE.Vector3(
    x + (bit & 1),
    y + ((bit >> 1) & 1),
    z + ((bit >> 2) & 1)
  );
}

function edgeKey(a, b, x, y, z) {
  const pa = gridPoint(a, x, y, z);
  const pb = gridPoint(b, x, y, z);

  const ka = `${pa.x},${pa.y},${pa.z}`;
  const kb = `${pb.x},${pb.y},${pb.z}`;

  return ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
}

function sdfAt(field, x, y, z) {
  const cx = clamp(x, 0, field.nx - 1);
  const cy = clamp(y, 0, field.ny - 1);
  const cz = clamp(z, 0, field.nz - 1);
  return field.sdf[cx + field.nx * (cy + field.ny * cz)];
}

function gradientAt(field, gx, gy, gz) {
  if (field.nx < 3 || field.ny < 3 || field.nz < 3) {
    return new THREE.Vector3(0, 1, 0);
  }

  const x = clamp(Math.round(gx), 1, field.nx - 2);
  const y = clamp(Math.round(gy), 1, field.ny - 2);
  const z = clamp(Math.round(gz), 1, field.nz - 2);

  const dx = sdfAt(field, x + 1, y, z) - sdfAt(field, x - 1, y, z);
  const dy = sdfAt(field, x, y + 1, z) - sdfAt(field, x, y - 1, z);
  const dz = sdfAt(field, x, y, z + 1) - sdfAt(field, x, y, z - 1);

  const g = new THREE.Vector3(dx, dy, dz);
  if (g.lengthSq() < 1e-16) g.set(0, 1, 0);
  return g.normalize();
}

export async function extractSurface(field, options = {}) {
  const iso = Number.isFinite(options.isoLevel) ? options.isoLevel : 0;
  const { nx, ny, nz, sdf, origin, cell } = field;

  const positions = [];
  const indices = [];
  const edgeCache = new Map();

  const addVertex = (world, key) => {
    const existing = edgeCache.get(key);
    if (existing !== undefined) return existing;

    const index = positions.length / 3;
    positions.push(world.x, world.y, world.z);
    edgeCache.set(key, index);
    return index;
  };

  const addTriangle = (a, b, c, gridA, gridB, gridC) => {
    if (a === b || b === c || a === c) return;

    const pa = new THREE.Vector3(positions[a * 3], positions[a * 3 + 1], positions[a * 3 + 2]);
    const pb = new THREE.Vector3(positions[b * 3], positions[b * 3 + 1], positions[b * 3 + 2]);
    const pc = new THREE.Vector3(positions[c * 3], positions[c * 3 + 1], positions[c * 3 + 2]);

    const normal = new THREE.Vector3()
      .subVectors(pb, pa)
      .cross(new THREE.Vector3().subVectors(pc, pa));

    if (normal.lengthSq() < 1e-18) return;

    const centerGrid = new THREE.Vector3()
      .add(gridA).add(gridB).add(gridC)
      .multiplyScalar(1 / 3);

    const g = gradientAt(field, centerGrid.x, centerGrid.y, centerGrid.z);

    if (normal.dot(g) < 0) {
      const tmp = b;
      b = c;
      c = tmp;
    }

    indices.push(a, b, c);
  };

  for (let z = 0; z < nz - 1; z++) {
    if ((z & 7) === 0) await tick();

    for (let y = 0; y < ny - 1; y++) {
      for (let x = 0; x < nx - 1; x++) {
        const base = x + nx * (y + ny * z);
        const vals = [
          sdf[base],
          sdf[base + 1],
          sdf[base + nx],
          sdf[base + 1 + nx],
          sdf[base + nx * ny],
          sdf[base + 1 + nx * ny],
          sdf[base + nx + nx * ny],
          sdf[base + 1 + nx + nx * ny]
        ];

        for (const tet of TETRAHEDRA) {
          const tv = tet.map((bit) => vals[bit]);
          const inside = tv.map((v) => v < iso);

          if (inside.every(Boolean) || !inside.some(Boolean)) continue;

          const points = [];

          for (const [a, b] of TETRA_EDGES) {
            if (inside[a] === inside[b]) continue;

            const va = tv[a];
            const vb = tv[b];
            let t = (iso - va) / (vb - va);

            if (!Number.isFinite(t)) t = 0.5;
            t = clamp(t, 0, 1);

            const ga = gridPoint(tet[a], x, y, z);
            const gb = gridPoint(tet[b], x, y, z);
            const gp = ga.clone().lerp(gb, t);

            const world = new THREE.Vector3(
              origin[0] + gp.x * cell,
              origin[1] + gp.y * cell,
              origin[2] + gp.z * cell
            );

            const key = edgeKey(tet[a], tet[b], x, y, z);
            const index = addVertex(world, key);

            points.push({ index, world, grid: gp });
          }

          if (points.length === 3) {
            addTriangle(
              points[0].index, points[1].index, points[2].index,
              points[0].grid, points[1].grid, points[2].grid
            );
          } else if (points.length === 4) {
            const centroid = new THREE.Vector3();
            for (const p of points) centroid.add(p.world);
            centroid.multiplyScalar(0.25);

            let normal = new THREE.Vector3()
              .subVectors(points[1].world, points[0].world)
              .cross(new THREE.Vector3().subVectors(points[2].world, points[0].world));

            if (normal.lengthSq() < 1e-16) {
              normal = new THREE.Vector3()
                .subVectors(points[2].world, points[0].world)
                .cross(new THREE.Vector3().subVectors(points[3].world, points[0].world));
            }

            if (normal.lengthSq() < 1e-16) continue;
            normal.normalize();

            const u = new THREE.Vector3().subVectors(points[0].world, centroid).normalize();
            const v = new THREE.Vector3().crossVectors(normal, u);
            const d = new THREE.Vector3();

            points.sort((p, q) => {
              d.subVectors(p.world, centroid);
              const ap = Math.atan2(d.dot(v), d.dot(u));
              d.subVectors(q.world, centroid);
              const aq = Math.atan2(d.dot(v), d.dot(u));
              return ap - aq;
            });

            addTriangle(
              points[0].index, points[1].index, points[2].index,
              points[0].grid, points[1].grid, points[2].grid
            );
            addTriangle(
              points[0].index, points[2].index, points[3].index,
              points[0].grid, points[2].grid, points[3].grid
            );
          }
        }
      }
    }
  }

  if (!indices.length) {
    throw new Error(
      'Marching tetrahedra produced no triangles. The SDF may contain no surface at this iso level.'
    );
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  geometry.setIndex(indices);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  return {
    geometry,
    stats: {
      vertexCount: positions.length / 3,
      triangleCount: indices.length / 3,
      edgeCount: edgeCache.size
    }
  };
}
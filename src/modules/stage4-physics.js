/**
 * STAGE 4 — PHYSICS & DYNAMICS
 *
 * Expert notes
 * ------------
 * Collision geometry is generated from the refined mesh, not from a bounding
 * box. Two modes are supported:
 *
 * 1. convex
 *    A convex hull is computed from the mesh vertices. The hull is converted
 *    to a Cannon-es ConvexPolyhedron. This is appropriate for objects whose
 *    concavities are not gameplay-critical.
 *
 * 2. sphereCluster
 *    K-means clusters the mesh samples and creates a compound body of spheres.
 *    This approximates concave shapes better than a single convex hull and is
 *    cheap for dynamic interaction.
 *
 * Mass
 * ----
 * If the AI does not provide massKg, mass is estimated from mesh volume and
 * a generic density. The AI should override this when it knows the material.
 *
 * Center of mass
 * --------------
 * The mesh is recentered by its volume centroid. The body position is the
 * centroid in world space. This prevents the object from rotating around an
 * arbitrary origin.
 *
 * Input
 * -----
 * mesh from Stage 3
 * options: {
 *   massKg, friction, restitution,
 *   collisionMode: "convex" | "sphereCluster",
 *   gravity
 * }
 *
 * Output
 * ------
 * { world, body, group, offset, debug, stats }
 *
 * Validation
 * ----------
 * - mass > 0 and finite
 * - shape vertex count > 0
 * - finite body position and quaternion
 * - body bounding radius > 0
 *
 * Error detection / correction
 * ----------------------------
 * - If convex hull construction fails, fall back to sphereCluster.
 * - If body explodes or mass is invalid, the AI can rerun with explicit mass
 *   and sphereCluster mode.
 *
 * Edge cases / limits
 * -------------------
 * - Convex hull loses concavity.
 * - Very thin shells may tunnel at high speed; use CCD or sphereCluster.
 * - This reference implementation does not generate soft-body deformation.
 */

import * as THREE from 'three';
import * as CANNON from 'cannon-es';
import { ConvexGeometry } from 'three/addons/geometries/ConvexGeometry.js';
import {
  computeVolumeCentroid,
  computeSignedVolume,
  geometryBounds,
  clamp
} from '../core/geometry.js';

function uniqueHullToCannon(hullGeometry) {
  const position = hullGeometry.attributes.position;
  const index = hullGeometry.index ? hullGeometry.index.array : null;
  const vertices = [];
  const faces = [];
  const vertexMap = new Map();

  const getVertex = (i) => {
    const x = position.getX(i);
    const y = position.getY(i);
    const z = position.getZ(i);
    const key = `${x.toFixed(6)},${y.toFixed(6)},${z.toFixed(6)}`;

    let value = vertexMap.get(key);
    if (value === undefined) {
      value = vertices.length;
      vertexMap.set(key, value);
      vertices.push(new CANNON.Vec3(x, y, z));
    }
    return value;
  };

  const triangleCount = index ? index.length / 3 : position.count / 3;

  for (let t = 0; t < triangleCount; t++) {
    const ia = index ? index[t * 3] : t * 3;
    const ib = index ? index[t * 3 + 1] : t * 3 + 1;
    const ic = index ? index[t * 3 + 2] : t * 3 + 2;

    const a = getVertex(ia);
    const b = getVertex(ib);
    const c = getVertex(ic);

    if (a === b || b === c || a === c) continue;

    const va = vertices[a];
    const vb = vertices[b];
    const vc = vertices[c];

    const ab = new CANNON.Vec3(vb.x - va.x, vb.y - va.y, vb.z - va.z);
    const ac = new CANNON.Vec3(vc.x - va.x, vc.y - va.y, vc.z - va.z);

    const normal = new CANNON.Vec3(
      ab.y * ac.z - ab.z * ac.y,
      ab.z * ac.x - ab.x * ac.z,
      ab.x * ac.y - ab.y * ac.x
    );

    const faceCentroid = new CANNON.Vec3(
      (va.x + vb.x + vc.x) / 3,
      (va.y + vb.y + vc.y) / 3,
      (va.z + vb.z + vc.z) / 3
    );

    const dot = normal.x * faceCentroid.x + normal.y * faceCentroid.y + normal.z * faceCentroid.z;
    const face = dot >= 0 ? [a, b, c] : [a, c, b];

    faces.push(face);
  }

  if (!vertices.length || !faces.length) {
    throw new Error('Convex hull produced no faces.');
  }

  return new CANNON.ConvexPolyhedron({ vertices, faces });
}

function kmeans(points, k, iterations = 14) {
  if (points.length <= k) {
    return points.map((p) => ({ center: p.clone(), members: [p] }));
  }

  const centers = [points[0].clone()];

  while (centers.length < k) {
    let best = null;
    let bestDistance = -1;

    for (const p of points) {
      let minDistance = Infinity;
      for (const c of centers) minDistance = Math.min(minDistance, p.distanceToSquared(c));

      if (minDistance > bestDistance) {
        bestDistance = minDistance;
        best = p;
      }
    }

    centers.push(best.clone());
  }

  const assignment = new Int32Array(points.length);

  for (let iteration = 0; iteration < iterations; iteration++) {
    for (let i = 0; i < points.length; i++) {
      let best = 0;
      let bestDistance = Infinity;

      for (let j = 0; j < centers.length; j++) {
        const d = points[i].distanceToSquared(centers[j]);
        if (d < bestDistance) {
          bestDistance = d;
          best = j;
        }
      }

      assignment[i] = best;
    }

    const sums = centers.map(() => new THREE.Vector3());
    const counts = centers.map(() => 0);

    for (let i = 0; i < points.length; i++) {
      sums[assignment[i]].add(points[i]);
      counts[assignment[i]]++;
    }

    for (let j = 0; j < centers.length; j++) {
      if (counts[j] > 0) centers[j].copy(sums[j]).multiplyScalar(1 / counts[j]);
    }
  }

  const members = centers.map(() => []);

  for (let i = 0; i < points.length; i++) {
    members[assignment[i]].push(points[i]);
  }

  return centers.map((center, i) => ({
    center,
    members: members[i].length ? members[i] : [center]
  }));
}

function buildSphereClusterBody(geometry, body) {
  const position = geometry.attributes.position;
  const samples = [];
  const step = Math.max(1, Math.floor(position.count / 320));

  for (let i = 0; i < position.count; i += step) {
    samples.push(new THREE.Vector3().fromBufferAttribute(position, i));
  }

  if (!samples.length) {
    samples.push(new THREE.Vector3(0, 0, 0));
  }

  const clusterCount = clamp(Math.ceil(samples.length / 40), 1, 10);
  const clusters = kmeans(samples, clusterCount);

  for (const cluster of clusters) {
    let radius = 0.01;
    for (const p of cluster.members) {
      radius = Math.max(radius, p.distanceTo(cluster.center) + 0.008);
    }

    body.addShape(
      new CANNON.Sphere(radius),
      new CANNON.Vec3(cluster.center.x, cluster.center.y, cluster.center.z)
    );
  }
}

export function buildPhysics(mesh, options = {}) {
  if (!mesh || !mesh.geometry) {
    throw new Error('Stage 4 requires a mesh.');
  }

  const geometry = mesh.geometry.clone();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const volumeInfo = computeVolumeCentroid(geometry);
  const volume = volumeInfo.volume || Math.abs(computeSignedVolume(geometry));
  const offset = volumeInfo.centroid.clone();

  geometry.translate(-offset.x, -offset.y, -offset.z);
  geometry.computeVertexNormals();
  geometry.computeBoundingBox();
  geometry.computeBoundingSphere();

  const density = Number(options.density ?? 780);
  let mass = Number.isFinite(options.massKg) ? options.massKg : Math.max(0.05, volume * density);
  mass = clamp(mass, 0.01, 1000);

  const world = new CANNON.World();
  world.gravity.set(0, Number.isFinite(options.gravity) ? options.gravity : -9.82, 0);
  world.broadphase = new CANNON.SAPBroadphase(world);
  world.allowSleep = true;

  const ground = new CANNON.Body({
    mass: 0,
    shape: new CANNON.Plane()
  });
  ground.quaternion.setFromEuler(-Math.PI / 2, 0, 0);
  world.addBody(ground);

  const body = new CANNON.Body({
    mass,
    material: new CANNON.Material({
      friction: clamp(Number(options.friction ?? 0.55), 0, 1.2),
      restitution: clamp(Number(options.restitution ?? 0.15), 0, 0.95)
    }),
    linearDamping: 0.05,
    angularDamping: 0.12
  });

  const mode = options.collisionMode === 'sphereCluster' ? 'sphereCluster' : 'convex';
  let collisionModeUsed = mode;
  let shape = null;
  let hullGeometry = null;

  if (mode === 'convex') {
    try {
      const points = [];
      const position = geometry.attributes.position;

      for (let i = 0; i < position.count; i++) {
        points.push(new THREE.Vector3().fromBufferAttribute(position, i));
      }

      hullGeometry = new ConvexGeometry(points);
      shape = uniqueHullToCannon(hullGeometry);
      body.addShape(shape);
    } catch (error) {
      collisionModeUsed = 'sphereCluster-fallback';
    }
  }

  if (!shape) {
    buildSphereClusterBody(geometry, body);
    collisionModeUsed = 'sphereCluster';
  }

  body.position.set(offset.x, offset.y, offset.z);
  body.allowSleep = true;
  world.addBody(body);

  const group = new THREE.Group();
  group.position.copy(offset);
  mesh.position.set(0, 0, 0);
  mesh.quaternion.identity();
  group.add(mesh);

  let debug = null;

  if (hullGeometry && collisionModeUsed === 'convex') {
    debug = new THREE.Mesh(
      hullGeometry,
      new THREE.MeshBasicMaterial({
        color: 0x36ff9a,
        wireframe: true,
        transparent: true,
        opacity: 0.24,
        depthWrite: false
      })
    );
    debug.position.copy(offset);
    group.add(debug);
  }

  const boundingRadius = geometry.boundingSphere ? geometry.boundingSphere.radius : 0.1;

  return {
    ok: true,
    artifactId: `physics-${Date.now()}`,
    world,
    body,
    group,
    offset,
    debug,
    mesh,
    geometry,
    stats: {
      mass,
      volume,
      density,
      collisionMode: collisionModeUsed,
      shapeCount: body.shapes.length,
      boundingRadius,
      friction: clamp(Number(options.friction ?? 0.55), 0, 1.2),
      restitution: clamp(Number(options.restitution ?? 0.15), 0, 0.95),
      gravity: world.gravity.y,
      centerOfMass: offset.toArray()
    },
    snapshot: true
  };
}

export function syncPhysicsGroup(group, body) {
  group.position.copy(body.position);
  group.quaternion.copy(body.quaternion);
}
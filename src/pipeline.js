import * as THREE from 'three';
import { fieldToPointCloud } from './core/field.js';
import { captureSnapshot } from './core/capture.js';
import { runRecognition } from './modules/stage1-recognition.js';
import { runReconstruction } from './modules/stage2-reconstruction.js';
import { refineMesh } from './modules/stage3-refining.js';
import { buildPhysics, syncPhysicsGroup } from './modules/stage4-physics.js';
import { buildRig } from './modules/stage5-rigging.js';

export class ReconstructionPipeline {
  constructor(scene, renderer, camera) {
    this.scene = scene;
    this.renderer = renderer;
    this.camera = camera;

    this.group = new THREE.Group();
    this.group.name = 'reconstruction-root';
    this.scene.add(this.group);

    this.artifacts = new Map();
    this.lastArtifactByKind = new Map();
    this.accepted = { 1: false, 2: false, 3: false, 4: false, 5: false };
    this.stage = 0;
    this.strokes = [];
    this.currentMesh = null;
    this.physics = null;
    this.animator = null;
    this.finished = false;
    this.lastToolResult = null;
  }

  resetVisuals() {
    this.group.clear();
    this.physics = null;
    this.currentMesh = null;
    this.animator = null;
  }

  begin(drawing) {
    this.resetVisuals();
    this.artifacts.clear();
    this.lastArtifactByKind.clear();
    this.accepted = { 1: false, 2: false, 3: false, 4: false, 5: false };
    this.stage = 0;
    this.finished = false;
    this.strokes = drawing.getStrokes();
    drawing.setVisible(false);
  }

  register(kind, artifact, id) {
    const artifactId = id || artifact.id || artifact.artifactId || `${kind}-${Date.now()}`;
    artifact.id = artifactId;
    artifact.kind = kind;
    this.artifacts.set(artifactId, artifact);
    this.lastArtifactByKind.set(kind, artifactId);
    return artifactId;
  }

  getArtifact(kind, explicitId) {
    const id = explicitId || this.lastArtifactByKind.get(kind);
    if (!id) throw new Error(`No ${kind} artifact exists. Run the earlier stage first.`);
    const artifact = this.artifacts.get(id);
    if (!artifact) throw new Error(`Artifact ${id} was not found.`);
    return artifact;
  }

  replaceCurrentMesh(mesh) {
    const parent = this.currentMesh?.parent || this.group;
    if (this.currentMesh) parent.remove(this.currentMesh);
    parent.add(mesh);
    this.currentMesh = mesh;
  }

  async stage1(args = {}) {
    const result = await runRecognition({
      strokes: this.strokes,
      args
    });

    if (!result.ok) {
      this.stage = Math.max(this.stage, 1);
      return result;
    }

    const field = result.artifact;
    this.register('volumeField', field, result.artifactId);

    const points = fieldToPointCloud(field);
    points.name = 'stage1-volume-cloud';
    this.resetVisuals();
    this.group.add(points);

    this.stage = 1;
    return result;
  }

  async stage2(args = {}) {
    if (!this.accepted[1]) {
      throw new Error('Stage 1 is not accepted. Call accept_stage for stage 1 first.');
    }

    const field = this.getArtifact('volumeField', args.volumeArtifactId);
    const result = await runReconstruction({ field, args });

    const geometry = result.geometry;
    const material = new THREE.MeshStandardMaterial({
      color: 0x9fb8d8,
      roughness: 0.72,
      metalness: 0.05,
      flatShading: false
    });

    const mesh = new THREE.Mesh(geometry, material);
    mesh.name = 'stage2-mesh';
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    this.resetVisuals();
    this.group.add(mesh);
    this.currentMesh = mesh;

    this.register('mesh', { geometry, mesh, stats: result.stats }, result.artifactId);
    this.stage = 2;

    return result;
  }

  async stage3(args = {}) {
    if (!this.accepted[2]) {
      throw new Error('Stage 2 is not accepted. Call accept_stage for stage 2 first.');
    }

    const source = this.getArtifact('mesh', args.meshArtifactId);
    const result = refineMesh(source.geometry, args);

    const mesh = new THREE.Mesh(result.geometry, result.material);
    mesh.name = 'stage3-refined';
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    this.replaceCurrentMesh(mesh);
    this.currentMesh = mesh;

    this.register(
      'refined',
      { geometry: result.geometry, material: result.material, mesh, stats: result.stats },
      result.artifactId
    );
    this.stage = 3;

    return result;
  }

  async stage4(args = {}) {
    if (!this.accepted[3]) {
      throw new Error('Stage 3 is not accepted. Call accept_stage for stage 3 first.');
    }

    const source = this.getArtifact('refined', args.meshArtifactId);
    const result = buildPhysics(source.mesh, args);

    this.group.clear();
    this.group.add(result.group);

    this.physics = result;
    this.currentMesh = result.mesh;

    this.register(
      'physics',
      { ...result, geometry: result.geometry },
      result.artifactId
    );
    this.stage = 4;

    return result;
  }

  async stage5(args = {}) {
    if (!this.accepted[4]) {
      throw new Error('Stage 4 is not accepted. Call accept_stage for stage 4 first.');
    }

    const source = this.getArtifact('physics', args.meshArtifactId);
    const result = buildRig(
      source.mesh.geometry,
      source.mesh.material,
      args
    );

    if (result.skinnedMesh) {
      const parent = source.mesh.parent;
      parent.remove(source.mesh);
      parent.add(result.skinnedMesh);
      result.skinnedMesh.position.set(0, 0, 0);
      this.currentMesh = result.skinnedMesh;
      this.animator = result.animate;
    }

    this.register('rig', result, result.artifactId);
    this.stage = 5;

    return result;
  }

  acceptStage({ stage, artifactId, notes }) {
    const stageNumber = Number(stage);

    if (!Number.isInteger(stageNumber) || stageNumber < 1 || stageNumber > 5) {
      throw new Error('stage must be an integer between 1 and 5.');
    }

    const kindByStage = {
      1: 'volumeField',
      2: 'mesh',
      3: 'refined',
      4: 'physics',
      5: 'rig'
    };

    const artifact = this.getArtifact(kindByStage[stageNumber], artifactId);

    if (stageNumber === 1 && !artifact.stats.valid) {
      throw new Error(
        'Stage 1 artifact is invalid. Rerun Stage 1 with larger brushScale or more strokes.'
      );
    }

    this.accepted[stageNumber] = true;

    if (stageNumber === 4 && this.physics?.debug) {
      this.physics.debug.visible = false;
    }

    return {
      ok: true,
      accepted: stageNumber,
      artifactId: artifact.id,
      notes: notes || '',
      nextStage: Math.min(5, stageNumber + 1)
    };
  }

  finalize(summary = '') {
    if (!this.accepted[5]) {
      throw new Error('Stage 5 is not accepted. Call accept_stage for stage 5 first.');
    }

    this.finished = true;

    if (this.physics?.body) {
      this.physics.body.wakeUp();
    }

    return {
      ok: true,
      finished: true,
      summary,
      artifacts: this.status().artifacts
    };
  }

  inspectStage({ artifactId }) {
    const artifact = this.artifacts.get(artifactId);
    if (!artifact) throw new Error(`Unknown artifact ${artifactId}.`);

    return {
      ok: true,
      artifactId,
      kind: artifact.kind,
      stats: artifact.stats || {}
    };
  }

  status() {
    return {
      ok: true,
      stage: this.stage,
      finished: this.finished,
      accepted: { ...this.accepted },
      artifactIds: Array.from(this.artifacts.keys()),
      artifacts: Array.from(this.artifacts.entries()).map(([id, artifact]) => ({
        id,
        kind: artifact.kind,
        stats: artifact.stats || {}
      })),
      hasStrokes: this.strokes.length > 0
    };
  }

  async handleTool(name, args = {}) {
    switch (name) {
      case 'get_pipeline_status':
        return this.status();
      case 'run_stage1_recognition':
        return this.stage1(args);
      case 'run_stage2_reconstruction':
        return this.stage2(args);
      case 'run_stage3_refining':
        return this.stage3(args);
      case 'run_stage4_physics':
        return this.stage4(args);
      case 'run_stage5_rigging':
        return this.stage5(args);
      case 'accept_stage':
        return this.acceptStage(args);
      case 'finalize_object':
        return this.finalize(args.summary);
      case 'inspect_stage':
        return this.inspectStage(args);
      default:
        throw new Error(`Unknown pipeline tool: ${name}`);
    }
  }

  capture() {
    return captureSnapshot(this.renderer, this.scene, this.camera, 512);
  }

  update(delta, elapsed) {
    if (this.physics) {
      this.physics.world.step(1 / 60, delta, 3);
      syncPhysicsGroup(this.physics.group, this.physics.body);
    }

    if (this.animator) {
      this.animator(elapsed);
    }
  }
}
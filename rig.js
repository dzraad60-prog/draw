import * as THREE from 'three';

/**
 * RiggingEngine (Stage 5 — Rigging & Animation)
 * ---------------------------------------------
 * Automatically determines whether the reconstructed 3D object requires rigging
 * (animal, character, machine, vehicle vs static), builds hierarchical bones,
 * computes geodesic/capsule skin weights, applies FABRIK IK, and bakes
 * standard THREE.AnimationClips for real-time playback and GLB export.
 */
export class RiggingEngine {
  constructor() {
    this.stage = 5;
    this.stageName = 'Rigging & Animation';
  }

  async process(input, context = {}) {
    const warnings = [];
    const errors = [];
    const onProgress = context.onProgress || (() => {});

    try {
      const { asset, physics, blueprint } = input || {};
      if (!asset || !asset.rootGroup || !Array.isArray(asset.parts)) {
        errors.push('Invalid RefinedAsset supplied to RiggingEngine.');
        return this._fail(errors, warnings);
      }

      onProgress(0.18, 'Stage 5/5 — Classifying structural articulation...');
      const rigPlan = this._deriveRigPlan(blueprint);

      if (!rigPlan.shouldRig || rigPlan.category === 'static') {
        onProgress(1.0, `Stage 5/5 — Static object (${rigPlan.reason}).`);
        return {
          ok: true,
          stage: this.stage,
          stageName: this.stageName,
          data: {
            rigged: false,
            category: rigPlan.category,
            reason: rigPlan.reason,
            skeleton: null,
            ikChains: [],
            facialMorphs: [],
            clips: [],
            mixer: null,
            update: () => {},
            dispose: () => {}
          },
          metrics: {
            rigged: false,
            category: rigPlan.category,
            boneCount: 0,
            clipCount: 0
          },
          warnings,
          errors
        };
      }

      onProgress(0.38, `Stage 5/5 — Building ${rigPlan.category} skeleton (${rigPlan.bones.length} bones)...`);
      const { rootBone, bones, boneMetaMap } = this._buildThreeBoneHierarchy(rigPlan.bones, asset.rootGroup);
      if (bones.length === 0) {
        errors.push('Rigging failed: generated 0 valid bones.');
        return this._fail(errors, warnings);
      }

      const skeleton = new THREE.Skeleton(bones);

      // Temporarily zero rootGroup transform so boneInverses store exact local-to-root inverses
      const savedPos = asset.rootGroup.position.clone();
      const savedQuat = asset.rootGroup.quaternion.clone();
      const savedScale = asset.rootGroup.scale.clone();
      asset.rootGroup.position.set(0, 0, 0);
      asset.rootGroup.quaternion.identity();
      asset.rootGroup.scale.set(1, 1, 1);
      asset.rootGroup.updateMatrixWorld(true);

      skeleton.calculateInverses();

      onProgress(0.58, 'Stage 5/5 — Computing capsule-affinity skin weights...');
      const skinnedMeshes = [];
      for (const part of asset.parts) {
        physics?.world?.disableSoftChainForPart?.(part.id);
        const sm = this._convertPartToSkinnedMesh(part, bones, boneMetaMap, skeleton);
        if (sm) skinnedMeshes.push(sm);
      }

      asset.rootGroup.position.copy(savedPos);
      asset.rootGroup.quaternion.copy(savedQuat);
      asset.rootGroup.scale.copy(savedScale);
      asset.rootGroup.updateMatrixWorld(true);

      if (skinnedMeshes.length === 0) {
        errors.push('Failed to bind any SkinnedMesh to skeleton.');
        return this._fail(errors, warnings);
      }

      onProgress(0.78, 'Stage 5/5 — Solving FABRIK IK & baking AnimationClips...');
      const ikSolvers = this._buildIKSolvers(rigPlan.ikChains, boneMetaMap);
      const clips = this._bakeProceduralAnimationClips({ bones, boneMetaMap, ikSolvers, rigPlan });

      const mixer = new THREE.AnimationMixer(asset.rootGroup);
      if (clips.length > 0) mixer.clipAction(clips[0]).play();

      const validation = this._validateRig(skinnedMeshes, skeleton, clips);
      warnings.push(...validation.warnings);
      if (!validation.valid) {
        errors.push(...validation.errors);
        return this._fail(errors, warnings);
      }

      onProgress(1.0, 'Stage 5/5 — Rigging & procedural animation active.');
      return {
        ok: true,
        stage: this.stage,
        stageName: this.stageName,
        data: {
          rigged: true,
          category: rigPlan.category,
          reason: rigPlan.reason,
          rootBone,
          skeleton,
          skinnedMeshes,
          ikChains: ikSolvers,
          facialMorphs: [],
          clips,
          mixer,
          update: (dt) => mixer.update(dt),
          dispose: () => {
            mixer.stopAllAction();
            mixer.uncacheRoot(asset.rootGroup);
            skeleton.dispose();
          }
        },
        metrics: {
          rigged: true,
          category: rigPlan.category,
          boneCount: bones.length,
          ikChainCount: ikSolvers.length,
          clipCount: clips.length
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

  _sanitizeName(str) {
    return String(str || 'node').trim().replace(/[^a-zA-Z0-9_-]+/g, '_') || 'node';
  }

  _deriveRigPlan(blueprint) {
    const comps = blueprint?.components || [];
    const category = blueprint?.category || 'static';
    const hasArticulatedParts = comps.some(c => ['limb', 'wheel', 'wing', 'tail', 'appendage'].includes(c.role));

    if (category === 'static' || comps.length <= 1 || !hasArticulatedParts) {
      return {
        shouldRig: false,
        category: 'static',
        reason: 'Static object — preserving clean unrigged topology.',
        animationStyle: 'none',
        bones: [],
        ikChains: []
      };
    }

    const core = comps.find(c => c.role === 'core') || comps[0];
    const cCenter = new THREE.Vector3(core.bounds.center.x, core.bounds.center.y, core.bounds.center.z);
    const cSize = core.bounds.size;

    const bones = [{
      name: 'root',
      parentName: '',
      partId: core.id,
      head: cCenter.clone(),
      tail: cCenter.clone().add(new THREE.Vector3(0, Math.max(0.05, cSize.y * 0.28), 0)),
      motionRole: 'root'
    }];

    const ikChains = [];
    for (const comp of comps) {
      if (comp.id === core.id) continue;
      const pts = comp.spinePoints.map(p => new THREE.Vector3(p.x, p.y, p.z));
      const pStart = pts[0], pEnd = pts[pts.length - 1];
      const dStart = pStart.distanceTo(cCenter), dEnd = pEnd.distanceTo(cCenter);
      const head = dStart <= dEnd ? pStart.clone() : pEnd.clone();
      const tail = dStart <= dEnd ? pEnd.clone() : pStart.clone();
      if (head.distanceTo(tail) < 0.025) tail.copy(head).add(new THREE.Vector3(0, 0.06, 0));

      const baseName = this._sanitizeName(comp.id);
      if (comp.role === 'wheel') {
        const wCenter = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
        bones.push({
          name: `${baseName}_wheel`,
          parentName: 'root',
          partId: comp.id,
          head: wCenter.clone(),
          tail: wCenter.clone().add(new THREE.Vector3(0.08, 0, 0)),
          motionRole: 'wheel'
        });
      } else {
        const mid = head.clone().lerp(tail, 0.5);
        const upperName = `${baseName}_upper`;
        const lowerName = `${baseName}_lower`;
        bones.push({
          name: upperName,
          parentName: 'root',
          partId: comp.id,
          head: head.clone(),
          tail: mid.clone(),
          motionRole: 'limb_upper'
        });
        bones.push({
          name: lowerName,
          parentName: upperName,
          partId: comp.id,
          head: mid.clone(),
          tail: tail.clone(),
          motionRole: 'limb_lower'
        });
        ikChains.push({
          name: `${baseName}_ik`,
          boneNames: [upperName, lowerName],
          poleAxis: [0, 0, 1]
        });
      }
    }

    const hasWheels = bones.some(b => b.motionRole === 'wheel');
    return {
      shouldRig: bones.length > 1,
      category: hasWheels ? 'vehicle' : category,
      reason: `Rigged ${bones.length} joint(s) across 3D articulated parts.`,
      animationStyle: hasWheels ? 'vehicle_drive' : 'character_idle',
      bones,
      ikChains
    };
  }

  _buildThreeBoneHierarchy(boneSpecs, rootGroup) {
    const byName = new Map();
    const boneMetaMap = new Map();
    const bones = [];
    const ordered = boneSpecs.slice().sort((a, b) => (a.parentName ? 1 : -1) - (b.parentName ? 1 : -1));

    for (const spec of ordered) {
      const cleanName = this._sanitizeName(spec.name);
      const bone = new THREE.Bone();
      bone.name = cleanName;
      byName.set(cleanName, bone);
      bones.push(bone);
      boneMetaMap.set(cleanName, {
        bone,
        spec: { ...spec, name: cleanName },
        headLocal: spec.head.clone(),
        tailLocal: spec.tail.clone(),
        restQuat: new THREE.Quaternion(),
        restPos: new THREE.Vector3()
      });
    }

    let rootBone = null;
    for (const spec of ordered) {
      const cleanName = this._sanitizeName(spec.name);
      const bone = byName.get(cleanName);
      const parent = spec.parentName ? byName.get(this._sanitizeName(spec.parentName)) : null;
      if (parent && parent !== bone) {
        parent.add(bone);
        const pMeta = boneMetaMap.get(parent.name);
        bone.position.copy(spec.head).sub(pMeta.headLocal);
      } else {
        if (!rootBone) rootBone = bone;
        rootGroup.add(bone);
        bone.position.copy(spec.head);
      }
      const meta = boneMetaMap.get(cleanName);
      meta.restPos.copy(bone.position);
      meta.restQuat.copy(bone.quaternion);
    }

    rootGroup.updateMatrixWorld(true);
    return { rootBone, bones, boneMetaMap };
  }

  _convertPartToSkinnedMesh(part, bones, boneMetaMap, skeleton) {
    const geo = part.geometry;
    const pos = geo.getAttribute('position');
    if (!pos || pos.count === 0) return null;

    const vCount = pos.count;
    const skinIndices = new Uint16Array(vCount * 4);
    const skinWeights = new Float32Array(vCount * 4);

    const boneSegs = bones.map((b, idx) => {
      const meta = boneMetaMap.get(b.name);
      return {
        idx,
        partId: meta.spec.partId,
        line: new THREE.Line3(meta.headLocal, meta.tailLocal)
      };
    });

    const vPos = new THREE.Vector3();
    const closest = new THREE.Vector3();
    const scores = new Float32Array(boneSegs.length);

    for (let v = 0; v < vCount; v++) {
      vPos.fromBufferAttribute(pos, v);
      for (let b = 0; b < boneSegs.length; b++) {
        const seg = boneSegs[b];
        seg.line.closestPointToPoint(vPos, true, closest);
        const dist = vPos.distanceTo(closest);
        const affinity = seg.partId === part.id ? 6.0 : 0.12;
        scores[b] = (1.0 / Math.pow(dist + 0.018, 3.0)) * affinity;
      }

      const topIdx = [0, 0, 0, 0], topVal = [0, 0, 0, 0];
      for (let b = 0; b < boneSegs.length; b++) {
        const s = scores[b];
        if (s > topVal[3]) {
          topVal[3] = s; topIdx[3] = b;
          for (let k = 3; k > 0 && topVal[k] > topVal[k - 1]; k--) {
            [topVal[k], topVal[k - 1]] = [topVal[k - 1], topVal[k]];
            [topIdx[k], topIdx[k - 1]] = [topIdx[k - 1], topIdx[k]];
          }
        }
      }

      let sum = topVal[0] + topVal[1] + topVal[2] + topVal[3];
      if (!(sum > 0)) { topIdx[0] = 0; topVal[0] = 1; sum = 1; }

      const v4 = v * 4;
      for (let k = 0; k < 4; k++) {
        skinIndices[v4 + k] = topIdx[k];
        skinWeights[v4 + k] = topVal[k] / sum;
      }
    }

    geo.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(skinIndices, 4));
    geo.setAttribute('skinWeight', new THREE.Float32BufferAttribute(skinWeights, 4));

    const parent = part.mesh.parent;
    const skinnedMesh = new THREE.SkinnedMesh(geo, part.mesh.material);
    skinnedMesh.name = this._sanitizeName(part.mesh.name);
    skinnedMesh.castShadow = true;
    skinnedMesh.receiveShadow = true;
    skinnedMesh.position.copy(part.mesh.position);
    skinnedMesh.quaternion.copy(part.mesh.quaternion);
    skinnedMesh.scale.copy(part.mesh.scale);
    skinnedMesh.bind(skeleton, new THREE.Matrix4());

    if (parent) {
      parent.remove(part.mesh);
      parent.add(skinnedMesh);
    }
    part.mesh = skinnedMesh;
    return skinnedMesh;
  }

  _buildIKSolvers(ikChains, boneMetaMap) {
    const solvers = [];
    for (const chain of ikChains) {
      const chainBones = (chain.boneNames || []).map(n => boneMetaMap.get(n)).filter(Boolean);
      if (chainBones.length < 2) continue;

      const lengths = [];
      for (let i = 0; i < chainBones.length - 1; i++) {
        lengths.push(Math.max(0.02, chainBones[i].headLocal.distanceTo(chainBones[i + 1].headLocal)));
      }
      lengths.push(Math.max(0.02, chainBones[chainBones.length - 1].headLocal.distanceTo(chainBones[chainBones.length - 1].tailLocal)));

      solvers.push({
        name: chain.name,
        chainBones,
        lengths,
        poleAxis: new THREE.Vector3(0, 0, 1),
        restEnd: chainBones[chainBones.length - 1].tailLocal.clone()
      });
    }
    return solvers;
  }

  _solveFABRIK(solver, targetLocal) {
    const bones = solver.chainBones, n = bones.length, lengths = solver.lengths;
    const pts = bones.map(b => b.headLocal.clone());
    pts.push(bones[n - 1].tailLocal.clone());

    const rootOrigin = pts[0].clone();
    const totalLen = lengths.reduce((a, b) => a + b, 0);
    if (rootOrigin.distanceTo(targetLocal) >= totalLen) {
      const dir = new THREE.Vector3().subVectors(targetLocal, rootOrigin).normalize();
      for (let i = 0; i < n; i++) pts[i + 1].copy(pts[i]).addScaledVector(dir, lengths[i]);
    } else {
      for (let iter = 0; iter < 6; iter++) {
        pts[n].copy(targetLocal);
        for (let i = n - 1; i >= 0; i--) {
          const dir = new THREE.Vector3().subVectors(pts[i], pts[i + 1]).normalize();
          pts[i].copy(pts[i + 1]).addScaledVector(dir, lengths[i]);
        }
        pts[0].copy(rootOrigin);
        for (let i = 0; i < n; i++) {
          const dir = new THREE.Vector3().subVectors(pts[i + 1], pts[i]).normalize();
          if (i === 0 && n >= 2) dir.addScaledVector(solver.poleAxis, 0.12).normalize();
          pts[i + 1].copy(pts[i]).addScaledVector(dir, lengths[i]);
        }
      }
    }

    const outQuats = [];
    for (let i = 0; i < n; i++) {
      const restDir = new THREE.Vector3()
        .subVectors(i < n - 1 ? bones[i + 1].headLocal : bones[i].tailLocal, bones[i].headLocal)
        .normalize();
      const newDir = new THREE.Vector3().subVectors(pts[i + 1], pts[i]).normalize();
      outQuats.push(new THREE.Quaternion().setFromUnitVectors(restDir, newDir));
    }
    return outQuats;
  }

  _bakeProceduralAnimationClips({ bones, boneMetaMap, ikSolvers, rigPlan }) {
    const duration = 2.4;
    const fps = 20;
    const frameCount = Math.round(duration * fps) + 1;
    const times = new Float32Array(frameCount);
    for (let f = 0; f < frameCount; f++) times[f] = (f / (frameCount - 1)) * duration;

    const boneQuatBuffers = new Map();
    for (const b of bones) boneQuatBuffers.set(b.name, new Float32Array(frameCount * 4));

    const style = rigPlan.animationStyle;
    const tmpEuler = new THREE.Euler();
    const tmpQuat = new THREE.Quaternion();

    for (let f = 0; f < frameCount; f++) {
      const phase = (f / (frameCount - 1)) * Math.PI * 2;
      for (const b of bones) b.quaternion.copy(boneMetaMap.get(b.name).restQuat);

      for (let bi = 0; bi < bones.length; bi++) {
        const b = bones[bi], meta = boneMetaMap.get(b.name), role = meta.spec.motionRole;
        if (style === 'vehicle_drive' && role === 'wheel') {
          tmpEuler.set(0, 0, -phase);
          b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
        } else if (role === 'root') {
          tmpEuler.set(0.03 * Math.sin(phase), 0.02 * Math.cos(phase), 0);
          b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
        }
      }

      if (style === 'character_idle') {
        for (let sIdx = 0; sIdx < ikSolvers.length; sIdx++) {
          const solver = ikSolvers[sIdx];
          const ikPhase = phase + sIdx * Math.PI;
          const target = solver.restEnd.clone().add(new THREE.Vector3(0, Math.max(0, Math.sin(ikPhase)) * 0.03, Math.cos(ikPhase) * 0.035));
          const deltaQuats = this._solveFABRIK(solver, target);
          for (let j = 0; j < solver.chainBones.length; j++) {
            solver.chainBones[j].bone.quaternion.copy(solver.chainBones[j].restQuat).premultiply(deltaQuats[j]);
          }
        }
      }

      for (const b of bones) {
        const buf = boneQuatBuffers.get(b.name), q = b.quaternion, f4 = f * 4;
        buf[f4] = q.x; buf[f4 + 1] = q.y; buf[f4 + 2] = q.z; buf[f4 + 3] = q.w;
      }
    }

    for (const b of bones) b.quaternion.copy(boneMetaMap.get(b.name).restQuat);
    const tracks = bones.map(b => new THREE.QuaternionKeyframeTrack(`${b.name}.quaternion`, times, boneQuatBuffers.get(b.name)));
    return [new THREE.AnimationClip('ProceduralMotion', duration, tracks)];
  }

  _validateRig(skinnedMeshes, skeleton) {
    const errors = [], warnings = [];
    if (!skeleton || !skeleton.bones || skeleton.bones.length === 0) errors.push('Skeleton has no bones.');
    for (let i = 0; i < skeleton.boneInverses.length; i++) {
      if (!skeleton.boneInverses[i] || skeleton.boneInverses[i].elements.some(v => !Number.isFinite(v))) {
        errors.push(`Bone inverse matrix #${i} invalid.`);
      }
    }
    return { valid: errors.length === 0, errors, warnings };
  }
}
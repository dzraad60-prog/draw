import * as THREE from 'three';

/**
 * RiggingEngine (Stage 5 — Rigging & Animation)
 * ---------------------------------------------
 * Automatically determines whether the reconstructed 3D object requires rigging
 * (animal, character, machine, vehicle vs static), builds hierarchical bones,
 * computes skin weights, applies FABRIK IK + facial morph targets, and bakes
 * standard THREE.AnimationClips for real-time playback and GLB export.
 */
export class RiggingEngine {
  constructor() {
    this.stage = 5;
    this.stageName = 'Rigging & Animation';
  }

  getToolDeclaration() {
    return {
      name: 'submit_rig_spec',
      description:
        'Determine if the 3D object should be rigged (animal, character, machine, vehicle) or remain static. ' +
        'If rigging applies, define the bone hierarchy, IK chains, facial rigging eligibility, and animation style.',
      parameters: {
        type: 'OBJECT',
        properties: {
          shouldRig: {
            type: 'BOOLEAN',
            description: 'False for static objects (vases, rocks, chairs, buildings); true for animals, characters, machines, vehicles.'
          },
          category: {
            type: 'STRING',
            enum: ['animal', 'character', 'machine', 'vehicle', 'static']
          },
          reason: {
            type: 'STRING',
            description: 'Short explanation for rigging decision.'
          },
          animationStyle: {
            type: 'STRING',
            enum: ['none', 'biped_idle_breathe', 'quadruped_idle_sway', 'creature_hover_swim', 'vehicle_drive', 'machine_articulate']
          },
          hasFacialRig: {
            type: 'BOOLEAN',
            description: 'True only if the object is an animal or character with a distinct head/face.'
          },
          bones: {
            type: 'ARRAY',
            description: 'Hierarchical bone definitions in world/object space.',
            items: {
              type: 'OBJECT',
              properties: {
                name: { type: 'STRING' },
                parentName: { type: 'STRING', description: 'Empty string for root bone.' },
                partId: { type: 'STRING', description: 'Associated component/part id if any.' },
                headPos: { type: 'ARRAY', items: { type: 'NUMBER' }, description: '[x,y,z] joint pivot.' },
                tailPos: { type: 'ARRAY', items: { type: 'NUMBER' }, description: '[x,y,z] bone tip.' },
                motionRole: {
                  type: 'STRING',
                  enum: ['root', 'spine', 'neck', 'head', 'limb_upper', 'limb_lower', 'wing', 'tail', 'wheel', 'rotor_turret']
                }
              },
              required: ['name', 'headPos', 'tailPos', 'motionRole']
            }
          },
          ikChains: {
            type: 'ARRAY',
            items: {
              type: 'OBJECT',
              properties: {
                name: { type: 'STRING' },
                boneNames: { type: 'ARRAY', items: { type: 'STRING' } },
                poleAxis: { type: 'ARRAY', items: { type: 'NUMBER' } }
              },
              required: ['name', 'boneNames']
            }
          }
        },
        required: ['shouldRig', 'category', 'reason']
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
      const { asset, physics, blueprint, aiClient = null, mode = 'gemini4-live' } = input || {};
      if (!asset || !asset.rootGroup || !Array.isArray(asset.parts)) {
        errors.push('Invalid RefinedAsset supplied to RiggingEngine.');
        return this._fail(errors, warnings);
      }

      let aiRigSpec = null;
      if (mode === 'gemini4-live') {
        if (!aiClient) {
          errors.push('Gemini 4 Live client missing in gemini4-live mode.');
          return this._fail(errors, warnings);
        }
        onProgress(0.15, 'Stage 5/5 — Consulting Gemini 4 Live for rigging classification...');
        const res = await this._queryGeminiRigSpec(aiClient, asset, blueprint);
        aiRigSpec = res?.args || null;
      }

      const rigPlan = this._resolveRigPlan(aiRigSpec, asset, blueprint, warnings);

      // Cleanly skip rigging for static objects
      if (!rigPlan.shouldRig || rigPlan.category === 'static') {
        onProgress(1.0, `Stage 5/5 — Static object (${rigPlan.reason}).`);
        return {
          ok: true,
          stage: this.stage,
          stageName: this.stageName,
          data: {
            rigged: false,
            category: rigPlan.category,
            reason: rigPlan.reason || 'Static object — no skeletal articulation required.',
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

      onProgress(0.35, `Stage 5/5 — Building ${rigPlan.category} skeleton (${rigPlan.bones.length} bones)...`);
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

      onProgress(0.55, 'Stage 5/5 — Computing geodesic capsule skin weights...');
      const skinnedMeshes = [];
      const facialMorphs = [];

      for (let i = 0; i < asset.parts.length; i++) {
        const part = asset.parts[i];
        // Disable XPBD soft-body vertex writes on parts that are now GPU-skinned
        physics?.world?.disableSoftChainForPart?.(part.id);

        const skinned = this._convertPartToSkinnedMesh(
          part,
          bones,
          boneMetaMap,
          skeleton,
          rigPlan,
          blueprint,
          facialMorphs,
          warnings
        );
        if (skinned) {
          skinnedMeshes.push(skinned);
        }
      }

      // Restore physics world transform on rootGroup
      asset.rootGroup.position.copy(savedPos);
      asset.rootGroup.quaternion.copy(savedQuat);
      asset.rootGroup.scale.copy(savedScale);
      asset.rootGroup.updateMatrixWorld(true);

      if (skinnedMeshes.length === 0) {
        errors.push('Failed to bind any SkinnedMesh to skeleton.');
        return this._fail(errors, warnings);
      }

      onProgress(0.75, 'Stage 5/5 — Initializing FABRIK IK solvers & baking AnimationClips...');
      const ikSolvers = this._buildIKSolvers(rigPlan.ikChains || [], boneMetaMap);

      const clips = this._bakeProceduralAnimationClips({
        rootGroup: asset.rootGroup,
        bones,
        boneMetaMap,
        ikSolvers,
        skinnedMeshes,
        facialMorphs,
        rigPlan
      });

      const mixer = new THREE.AnimationMixer(asset.rootGroup);
      if (clips.length > 0) {
        const action = mixer.clipAction(clips[0]);
        action.play();
      }

      onProgress(0.92, 'Stage 5/5 — Validating skin weights, bone inverses & animation tracks...');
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
          facialMorphs,
          clips,
          mixer,
          update: (dt) => {
            mixer.update(dt);
          },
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
          facialMorphCount: facialMorphs.length,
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

  async _queryGeminiRigSpec(aiClient, asset, blueprint) {
    const compSummaries = blueprint.components.map(c => ({
      id: c.id,
      name: c.name,
      role: c.role,
      center: c.bounds.center,
      size: c.bounds.size,
      spineStart: c.spinePoints[0],
      spineEnd: c.spinePoints[c.spinePoints.length - 1]
    }));

    const prompt = [
      'STAGE 5 — RIGGING, IK, FACIAL RIG & PROCEDURAL ANIMATION.',
      `Object: "${blueprint.label}" (${blueprint.category}) — ${blueprint.description}`,
      `Components: ${JSON.stringify(compSummaries)}`,
      `Connections: ${JSON.stringify(blueprint.connections || [])}`,
      '',
      'INSTRUCTIONS:',
      '1. Decide if this object should be rigged (shouldRig: false for static furniture/rocks/vases/buildings; true for animals, characters, machines, vehicles).',
      '2. If shouldRig is true, generate a clean bone hierarchy (root -> spine -> head/limbs/tails/wings or chassis -> wheels/turret) using the exact coordinates above.',
      '3. Specify IK chains for legs/arms/tentacles and set hasFacialRig=true only for characters/animals with a head.',
      '4. Call submit_rig_spec now.'
    ].join('\n');

    return aiClient.invokeStageTool('submit_rig_spec', prompt, [], 40000);
  }

  // ---------------------------------------------------------------------------
  // 1. Resolve Rig Plan (AI + Deterministic Geometric Fallback / Sanity Check)
  // ---------------------------------------------------------------------------
  _resolveRigPlan(aiSpec, asset, blueprint, warnings) {
    const category = aiSpec?.category || blueprint.category || 'static';
    const hasArticulatedParts = blueprint.components.some(
      c => ['limb', 'head', 'wing', 'tail', 'wheel', 'appendage'].includes(c.role)
    );

    const shouldRig = aiSpec?.shouldRig ?? (category !== 'static' && (blueprint.components.length > 1 || hasArticulatedParts));
    if (!shouldRig || category === 'static') {
      return {
        shouldRig: false,
        category: 'static',
        reason: aiSpec?.reason || 'Static object — no skeletal rigging required.',
        animationStyle: 'none',
        hasFacialRig: false,
        bones: [],
        ikChains: []
      };
    }

    // Validate AI bones if present; otherwise derive anatomically/mechanically from blueprint components
    let bones = [];
    if (Array.isArray(aiSpec?.bones) && aiSpec.bones.length >= 2) {
      bones = aiSpec.bones
        .filter(b => b.name && Array.isArray(b.headPos) && Array.isArray(b.tailPos))
        .map(b => ({
          name: b.name,
          parentName: b.parentName || '',
          partId: b.partId || '',
          head: new THREE.Vector3(b.headPos[0], b.headPos[1], b.headPos[2]),
          tail: new THREE.Vector3(b.tailPos[0], b.tailPos[1], b.tailPos[2]),
          motionRole: b.motionRole || 'spine'
        }))
        .filter(b => Number.isFinite(b.head.x) && Number.isFinite(b.tail.x));
    }

    if (bones.length < 2) {
      warnings.push('Deriving bone hierarchy directly from component spines & connections.');
      const derived = this._deriveSkeletonFromBlueprint(blueprint, category);
      bones = derived.bones;
      return {
        shouldRig: bones.length > 0,
        category,
        reason: aiSpec?.reason || `Procedural ${category} skeleton derived from component topology.`,
        animationStyle: aiSpec?.animationStyle || this._defaultAnimForCategory(category),
        hasFacialRig: aiSpec?.hasFacialRig ?? (category === 'animal' || category === 'character'),
        bones,
        ikChains: derived.ikChains
      };
    }

    return {
      shouldRig: true,
      category,
      reason: aiSpec?.reason || `Rigged as ${category}.`,
      animationStyle: aiSpec?.animationStyle || this._defaultAnimForCategory(category),
      hasFacialRig: aiSpec?.hasFacialRig ?? (category === 'animal' || category === 'character'),
      bones,
      ikChains: aiSpec?.ikChains || []
    };
  }

  _defaultAnimForCategory(cat) {
    if (cat === 'character') return 'biped_idle_breathe';
    if (cat === 'animal') return 'quadruped_idle_sway';
    if (cat === 'vehicle') return 'vehicle_drive';
    if (cat === 'machine') return 'machine_articulate';
    return 'none';
  }

  _deriveSkeletonFromBlueprint(blueprint, category) {
    const comps = blueprint.components;
    const core = comps.find(c => c.role === 'core') || comps[0];
    const cCenter = new THREE.Vector3(core.bounds.center.x, core.bounds.center.y, core.bounds.center.z);
    const cSize = core.bounds.size;

    const bones = [];
    const ikChains = [];

    // Root bone at core center
    bones.push({
      name: 'root',
      parentName: '',
      partId: core.id,
      head: cCenter.clone(),
      tail: cCenter.clone().add(new THREE.Vector3(0, Math.max(0.05, cSize.y * 0.25), 0)),
      motionRole: 'root'
    });

    // Core spine bone(s)
    const spinePts = core.spinePoints || [];
    if (spinePts.length >= 2) {
      const p0 = new THREE.Vector3(spinePts[0].x, spinePts[0].y, spinePts[0].z);
      const p1 = new THREE.Vector3(
        spinePts[spinePts.length - 1].x,
        spinePts[spinePts.length - 1].y,
        spinePts[spinePts.length - 1].z
      );
      if (p0.distanceTo(p1) > 0.03) {
        bones.push({
          name: 'spine_main',
          parentName: 'root',
          partId: core.id,
          head: p0,
          tail: p1,
          motionRole: 'spine'
        });
      }
    }

    const spineParent = bones.some(b => b.name === 'spine_main') ? 'spine_main' : 'root';

    for (const comp of comps) {
      if (comp.id === core.id) continue;
      const pts = comp.spinePoints.map(p => new THREE.Vector3(p.x, p.y, p.z));
      const pStart = pts[0];
      const pEnd = pts[pts.length - 1];

      // Orient bone so head is closer to core center
      const dStart = pStart.distanceTo(cCenter);
      const dEnd = pEnd.distanceTo(cCenter);
      const head = dStart <= dEnd ? pStart.clone() : pEnd.clone();
      const tail = dStart <= dEnd ? pEnd.clone() : pStart.clone();
      if (head.distanceTo(tail) < 0.025) {
        tail.copy(head).add(new THREE.Vector3(0, 0.06, 0));
      }

      if (comp.role === 'limb' || comp.role === 'appendage' || comp.role === 'tail') {
        const mid = head.clone().lerp(tail, 0.5);
        const upperName = `${comp.id}_upper`;
        const lowerName = `${comp.id}_lower`;
        const isTail = comp.role === 'tail';

        bones.push({
          name: upperName,
          parentName: spineParent,
          partId: comp.id,
          head: head.clone(),
          tail: mid.clone(),
          motionRole: isTail ? 'tail' : 'limb_upper'
        });
        bones.push({
          name: lowerName,
          parentName: upperName,
          partId: comp.id,
          head: mid.clone(),
          tail: tail.clone(),
          motionRole: isTail ? 'tail' : 'limb_lower'
        });

        if (!isTail && (category === 'animal' || category === 'character')) {
          ikChains.push({
            name: `${comp.id}_ik`,
            boneNames: [upperName, lowerName],
            poleAxis: [0, 0, 1]
          });
        }
      } else if (comp.role === 'head') {
        bones.push({
          name: `${comp.id}_head`,
          parentName: spineParent,
          partId: comp.id,
          head,
          tail,
          motionRole: 'head'
        });
      } else if (comp.role === 'wing') {
        bones.push({
          name: `${comp.id}_wing`,
          parentName: spineParent,
          partId: comp.id,
          head,
          tail,
          motionRole: 'wing'
        });
      } else if (comp.role === 'wheel') {
        const wCenter = new THREE.Vector3(comp.bounds.center.x, comp.bounds.center.y, comp.bounds.center.z);
        bones.push({
          name: `${comp.id}_wheel`,
          parentName: 'root',
          partId: comp.id,
          head: wCenter.clone(),
          tail: wCenter.clone().add(new THREE.Vector3(0.08, 0, 0)),
          motionRole: 'wheel'
        });
      } else {
        bones.push({
          name: `${comp.id}_bone`,
          parentName: spineParent,
          partId: comp.id,
          head,
          tail,
          motionRole: category === 'machine' ? 'rotor_turret' : 'spine'
        });
      }
    }

    return { bones, ikChains };
  }

  // ---------------------------------------------------------------------------
  // 2. Build Three.js Bone Hierarchy in rootGroup Local Space
  // ---------------------------------------------------------------------------
  _buildThreeBoneHierarchy(boneSpecs, rootGroup) {
    const byName = new Map();
    const boneMetaMap = new Map();
    const bones = [];

    // Ensure root exists first
    const ordered = boneSpecs.slice().sort((a, b) => (a.parentName ? 1 : -1) - (b.parentName ? 1 : -1));

    for (const spec of ordered) {
      const bone = new THREE.Bone();
      bone.name = spec.name;
      byName.set(spec.name, bone);
      bones.push(bone);
      boneMetaMap.set(spec.name, {
        bone,
        spec,
        headLocal: spec.head.clone(),
        tailLocal: spec.tail.clone(),
        restQuat: new THREE.Quaternion(),
        restPos: new THREE.Vector3()
      });
    }

    let rootBone = null;
    for (const spec of ordered) {
      const bone = byName.get(spec.name);
      const parent = spec.parentName ? byName.get(spec.parentName) : null;
      if (parent && parent !== bone) {
        parent.add(bone);
        const pMeta = boneMetaMap.get(parent.name);
        bone.position.copy(spec.head).sub(pMeta.headLocal);
      } else {
        if (!rootBone) rootBone = bone;
        rootGroup.add(bone);
        bone.position.copy(spec.head);
      }
      const meta = boneMetaMap.get(spec.name);
      meta.restPos.copy(bone.position);
      meta.restQuat.copy(bone.quaternion);
    }

    rootGroup.updateMatrixWorld(true);
    return { rootBone, bones, boneMetaMap };
  }

  // ---------------------------------------------------------------------------
  // 3. Geodesic/Capsule Skin Weights + Facial Morph Targets + SkinnedMesh Binding
  // ---------------------------------------------------------------------------
  _convertPartToSkinnedMesh(part, bones, boneMetaMap, skeleton, rigPlan, blueprint, facialMorphs, warnings) {
    const geo = part.geometry;
    const pos = geo.getAttribute('position');
    if (!pos || pos.count === 0) return null;

    // Build facial morph targets on head or organic body containing head
    const hasHead = part.role === 'head' ||
      (part.mergedComponents || []).some(c => c.role === 'head');
    if (rigPlan.hasFacialRig && hasHead) {
      this._addProceduralFacialMorphs(part, blueprint, facialMorphs);
    }

    const vCount = pos.count;
    const skinIndices = new Uint16Array(vCount * 4);
    const skinWeights = new Float32Array(vCount * 4);

    // Precompute bone segments in rootGroup local space
    const boneSegs = bones.map((b, idx) => {
      const meta = boneMetaMap.get(b.name);
      return {
        idx,
        partId: meta.spec.partId,
        line: new THREE.Line3(meta.headLocal, meta.tailLocal),
        length: Math.max(0.02, meta.headLocal.distanceTo(meta.tailLocal))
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

        // Component affinity prevents nearby limbs from stealing torso/opposite-limb weights
        let affinity = 1.0;
        if (seg.partId && part.id && !part.id.startsWith('sdf_')) {
          affinity = seg.partId === part.id ? 6.0 : 0.12;
        } else if (part.mergedComponents?.length && seg.partId) {
          const belongs = part.mergedComponents.some(c => c.id === seg.partId);
          affinity = belongs ? 2.5 : 0.35;
        }

        const falloff = 1.0 / Math.pow(dist + 0.015, 3.2);
        scores[b] = falloff * affinity;
      }

      // Select top 4 influencing bones
      const topIdx = [0, 0, 0, 0];
      const topVal = [0, 0, 0, 0];

      for (let b = 0; b < boneSegs.length; b++) {
        const s = scores[b];
        if (s > topVal[3]) {
          topVal[3] = s;
          topIdx[3] = b;
          for (let k = 3; k > 0 && topVal[k] > topVal[k - 1]; k--) {
            [topVal[k], topVal[k - 1]] = [topVal[k - 1], topVal[k]];
            [topIdx[k], topIdx[k - 1]] = [topIdx[k - 1], topIdx[k]];
          }
        }
      }

      let sum = topVal[0] + topVal[1] + topVal[2] + topVal[3];
      if (!(sum > 0)) {
        topIdx[0] = 0;
        topVal[0] = 1;
        sum = 1;
      }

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
    skinnedMesh.name = part.mesh.name;
    skinnedMesh.castShadow = true;
    skinnedMesh.receiveShadow = true;
    skinnedMesh.position.copy(part.mesh.position);
    skinnedMesh.quaternion.copy(part.mesh.quaternion);
    skinnedMesh.scale.copy(part.mesh.scale);
    if (geo.morphAttributes.position?.length) {
      skinnedMesh.updateMorphTargets();
    }

    // Bind with identity bindMatrix while rootGroup is zeroed -> clean local inverseBindMatrices
    skinnedMesh.bind(skeleton, new THREE.Matrix4());

    if (parent) {
      parent.remove(part.mesh);
      parent.add(skinnedMesh);
    }
    part.mesh = skinnedMesh;
    return skinnedMesh;
  }

  _addProceduralFacialMorphs(part, blueprint, facialMorphs) {
    const geo = part.geometry;
    const pos = geo.getAttribute('position');
    const headComp = (part.mergedComponents || []).find(c => c.role === 'head') || part.componentRef;
    if (!headComp?.bounds?.center) return;

    const hc = new THREE.Vector3(headComp.bounds.center.x, headComp.bounds.center.y, headComp.bounds.center.z);
    const hs = headComp.bounds.size;
    const headRad = Math.max(0.05, Math.max(hs.x, hs.y, hs.z) * 0.52);

    const blinkOffsets = new Float32Array(pos.count * 3);
    const jawOffsets = new Float32Array(pos.count * 3);

    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i), vy = pos.getY(i), vz = pos.getZ(i);
      const dx = vx - hc.x, dy = vy - hc.y, dz = vz - hc.z;
      const dist = Math.hypot(dx, dy, dz);
      const i3 = i * 3;

      if (dist < headRad * 1.15 && dz > 0) {
        // Upper-front eye band compression for blink
        const eyeY = hc.y + hs.y * 0.14;
        const eyeDist = Math.abs(vy - eyeY);
        const sideEye = Math.abs(Math.abs(dx) - hs.x * 0.22);
        if (eyeDist < hs.y * 0.14 && sideEye < hs.x * 0.18) {
          const w = (1 - eyeDist / (hs.y * 0.14)) * (1 - sideEye / (hs.x * 0.18));
          blinkOffsets[i3 + 1] = -hs.y * 0.05 * w;
        }

        // Lower-front jaw/muzzle opening
        if (dy < -hs.y * 0.05) {
          const w = THREE.MathUtils.clamp((-dy - hs.y * 0.05) / (hs.y * 0.45), 0, 1) * (dz / headRad);
          jawOffsets[i3 + 1] = -hs.y * 0.085 * w;
          jawOffsets[i3 + 2] = -hs.z * 0.025 * w;
        }
      }
    }

    const blinkAttr = new THREE.Float32BufferAttribute(blinkOffsets, 3);
    blinkAttr.name = 'blink';
    const jawAttr = new THREE.Float32BufferAttribute(jawOffsets, 3);
    jawAttr.name = 'jawOpen';

    geo.morphAttributes.position = [blinkAttr, jawAttr];
    geo.morphTargetsRelative = true;
    facialMorphs.push({ partId: part.id, targets: ['blink', 'jawOpen'] });
  }

  // ---------------------------------------------------------------------------
  // 4. FABRIK Inverse Kinematics Solver
  // ---------------------------------------------------------------------------
  _buildIKSolvers(ikChains, boneMetaMap) {
    const solvers = [];
    for (const chain of ikChains) {
      const chainBones = (chain.boneNames || [])
        .map(name => boneMetaMap.get(name))
        .filter(Boolean);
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
        poleAxis: Array.isArray(chain.poleAxis)
          ? new THREE.Vector3(chain.poleAxis[0], chain.poleAxis[1], chain.poleAxis[2]).normalize()
          : new THREE.Vector3(0, 0, 1),
        restEnd: chainBones[chainBones.length - 1].tailLocal.clone()
      });
    }
    return solvers;
  }

  _solveFABRIK(solver, targetLocal) {
    const bones = solver.chainBones;
    const n = bones.length;
    const lengths = solver.lengths;

    // Joint points [0..n] (n bones => n+1 points)
    const pts = bones.map(b => b.headLocal.clone());
    pts.push(bones[n - 1].tailLocal.clone());

    const rootOrigin = pts[0].clone();
    const totalLen = lengths.reduce((a, b) => a + b, 0);
    const targetDist = rootOrigin.distanceTo(targetLocal);

    if (targetDist >= totalLen) {
      const dir = new THREE.Vector3().subVectors(targetLocal, rootOrigin).normalize();
      for (let i = 0; i < n; i++) {
        pts[i + 1].copy(pts[i]).addScaledVector(dir, lengths[i]);
      }
    } else {
      // 6 FABRIK iterations
      for (let iter = 0; iter < 6; iter++) {
        // Backward pass from effector to root
        pts[n].copy(targetLocal);
        for (let i = n - 1; i >= 0; i--) {
          const dir = new THREE.Vector3().subVectors(pts[i], pts[i + 1]).normalize();
          pts[i].copy(pts[i + 1]).addScaledVector(dir, lengths[i]);
        }
        // Forward pass from pinned root to effector
        pts[0].copy(rootOrigin);
        for (let i = 0; i < n; i++) {
          const dir = new THREE.Vector3().subVectors(pts[i + 1], pts[i]).normalize();
          // Mild pole-vector bend bias on middle joint so knees/elbows bend naturally
          if (i === 0 && n >= 2) {
            dir.addScaledVector(solver.poleAxis, 0.12).normalize();
          }
          pts[i + 1].copy(pts[i]).addScaledVector(dir, lengths[i]);
        }
      }
    }

    // Convert solved joint directions into relative delta quaternions for each bone
    const outQuats = [];
    for (let i = 0; i < n; i++) {
      const restDir = new THREE.Vector3()
        .subVectors(i < n - 1 ? bones[i + 1].headLocal : bones[i].tailLocal, bones[i].headLocal)
        .normalize();
      const newDir = new THREE.Vector3().subVectors(pts[i + 1], pts[i]).normalize();
      const deltaQ = new THREE.Quaternion().setFromUnitVectors(restDir, newDir);
      outQuats.push(deltaQ);
    }
    return outQuats;
  }

  // ---------------------------------------------------------------------------
  // 5. Procedural Animation Clip Baker (Exports cleanly into GLB!)
  // ---------------------------------------------------------------------------
  _bakeProceduralAnimationClips({ bones, boneMetaMap, ikSolvers, skinnedMeshes, facialMorphs, rigPlan }) {
    const duration = 2.4;
    const fps = 20;
    const frameCount = Math.round(duration * fps) + 1;
    const times = new Float32Array(frameCount);
    for (let f = 0; f < frameCount; f++) times[f] = (f / (frameCount - 1)) * duration;

    const boneQuatBuffers = new Map();
    for (const b of bones) {
      boneQuatBuffers.set(b.name, new Float32Array(frameCount * 4));
    }

    const morphTracksData = [];
    for (const fm of facialMorphs) {
      const mesh = skinnedMeshes.find(m => m.name === fm.partId || m.morphTargetInfluences?.length === 2);
      if (mesh && mesh.morphTargetInfluences?.length >= 2) {
        morphTracksData.push({
          mesh,
          values: new Float32Array(frameCount * 2)
        });
      }
    }

    const style = rigPlan.animationStyle;
    const tmpEuler = new THREE.Euler();
    const tmpQuat = new THREE.Quaternion();

    for (let f = 0; f < frameCount; f++) {
      const phase = (f / (frameCount - 1)) * Math.PI * 2;

      // Reset all bones to rest quaternion before applying procedural motion + IK
      for (const b of bones) {
        const meta = boneMetaMap.get(b.name);
        b.quaternion.copy(meta.restQuat);
      }

      // Apply role-based procedural motion
      for (let bi = 0; bi < bones.length; bi++) {
        const b = bones[bi];
        const meta = boneMetaMap.get(b.name);
        const role = meta.spec.motionRole;

        if (style === 'vehicle_drive') {
          if (role === 'wheel') {
            tmpEuler.set(0, 0, -phase);
            tmpQuat.setFromEuler(tmpEuler);
            b.quaternion.multiply(tmpQuat);
          } else if (role === 'root') {
            tmpEuler.set(0.015 * Math.sin(phase * 2), 0, 0.012 * Math.cos(phase * 2));
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          }
        } else if (style === 'machine_articulate') {
          if (role === 'rotor_turret') {
            tmpEuler.set(0, phase, 0);
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          } else if (role === 'limb_upper' || role === 'limb_lower') {
            tmpEuler.set(0.22 * Math.sin(phase + bi), 0, 0);
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          }
        } else {
          // Organic character / animal / creature breathing, sway, wings & tail wave
          if (role === 'spine' || role === 'root') {
            tmpEuler.set(0.045 * Math.sin(phase), 0.03 * Math.cos(phase), 0.025 * Math.sin(phase));
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          } else if (role === 'head' || role === 'neck') {
            tmpEuler.set(0.08 * Math.sin(phase + 0.6), 0.12 * Math.sin(phase * 0.5), 0);
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          } else if (role === 'tail') {
            tmpEuler.set(0.08 * Math.sin(phase * 2 + bi * 0.7), 0.24 * Math.sin(phase + bi * 0.8), 0);
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          } else if (role === 'wing') {
            const side = meta.headLocal.x >= 0 ? 1 : -1;
            tmpEuler.set(0, 0, side * 0.32 * Math.sin(phase * 2));
            b.quaternion.multiply(tmpQuat.setFromEuler(tmpEuler));
          }
        }
      }

      // Apply FABRIK IK stepping motion on limbs (characters/animals)
      if (style === 'biped_idle_breathe' || style === 'quadruped_idle_sway') {
        for (let sIdx = 0; sIdx < ikSolvers.length; sIdx++) {
          const solver = ikSolvers[sIdx];
          const ikPhase = phase + sIdx * Math.PI;
          const stepLift = Math.max(0, Math.sin(ikPhase)) * 0.035;
          const stepFwd = Math.cos(ikPhase) * 0.04;
          const target = solver.restEnd.clone().add(new THREE.Vector3(0, stepLift, stepFwd));
          const deltaQuats = this._solveFABRIK(solver, target);

          for (let j = 0; j < solver.chainBones.length; j++) {
            const bone = solver.chainBones[j].bone;
            bone.quaternion.copy(solver.chainBones[j].restQuat).premultiply(deltaQuats[j]);
          }
        }
      }

      // Record frame quaternions
      for (const b of bones) {
        const buf = boneQuatBuffers.get(b.name);
        const q = b.quaternion;
        const f4 = f * 4;
        buf[f4] = q.x;
        buf[f4 + 1] = q.y;
        buf[f4 + 2] = q.z;
        buf[f4 + 3] = q.w;
      }

      // Record facial blink & subtle breathing jaw motion
      const blinkWave = Math.pow(Math.max(0, Math.sin(phase * 0.5 - 1.2)), 18);
      const jawWave = 0.2 * (0.5 + 0.5 * Math.sin(phase));
      for (const mt of morphTracksData) {
        const f2 = f * 2;
        mt.values[f2] = blinkWave;
        mt.values[f2 + 1] = jawWave;
      }
    }

    // Reset bones cleanly to rest pose before building clip
    for (const b of bones) {
      b.quaternion.copy(boneMetaMap.get(b.name).restQuat);
    }

    const tracks = [];
    for (const b of bones) {
      tracks.push(new THREE.QuaternionKeyframeTrack(`${b.name}.quaternion`, times, boneQuatBuffers.get(b.name)));
    }
    for (const mt of morphTracksData) {
      tracks.push(new THREE.NumberKeyframeTrack(`${mt.mesh.name}.morphTargetInfluences`, times, mt.values));
    }

    return [new THREE.AnimationClip('ProceduralMotion', duration, tracks)];
  }

  // ---------------------------------------------------------------------------
  // 6. Validation Gate
  // ---------------------------------------------------------------------------
  _validateRig(skinnedMeshes, skeleton, clips) {
    const errors = [];
    const warnings = [];

    if (!skeleton || !skeleton.bones || skeleton.bones.length === 0) {
      errors.push('Skeleton has no bones.');
    }

    for (let i = 0; i < skeleton.boneInverses.length; i++) {
      const m = skeleton.boneInverses[i];
      if (!m || m.elements.some(v => !Number.isFinite(v))) {
        errors.push(`Bone inverse matrix #${i} contains NaN/Infinity.`);
      }
    }

    const boneCount = skeleton.bones.length;
    for (const sm of skinnedMeshes) {
      const idx = sm.geometry.getAttribute('skinIndex');
      const wgt = sm.geometry.getAttribute('skinWeight');
      if (!idx || !wgt) {
        errors.push(`SkinnedMesh "${sm.name}" missing skinIndex/skinWeight attributes.`);
        continue;
      }
      const stride = Math.max(1, Math.floor(idx.count / 250));
      for (let v = 0; v < idx.count; v += stride) {
        const wSum = wgt.getX(v) + wgt.getY(v) + wgt.getZ(v) + wgt.getW(v);
        if (!Number.isFinite(wSum) || Math.abs(wSum - 1.0) > 0.02) {
          errors.push(`SkinnedMesh "${sm.name}" vertex #${v} has unnormalized skin weights (sum=${wSum}).`);
          break;
        }
        const indices = [idx.getX(v), idx.getY(v), idx.getZ(v), idx.getW(v)];
        if (indices.some(bi => bi < 0 || bi >= boneCount)) {
          errors.push(`SkinnedMesh "${sm.name}" vertex #${v} references out-of-bounds bone index.`);
          break;
        }
      }
    }

    if (!clips || clips.length === 0 || clips[0].tracks.length === 0) {
      warnings.push('No procedural AnimationClip tracks were generated.');
    }

    return { valid: errors.length === 0, errors, warnings };
  }
}
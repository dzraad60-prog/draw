import * as THREE from 'three';

export class AirDrawing {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.name = 'air-drawing';
    scene.add(this.group);

    this.strokes = [];
    this.current = null;
    this.brushRadius = 0.012;
    this.color = 0xffffff;
    this.visible = true;
  }

  setBrushRadius(value) {
    this.brushRadius = Math.max(0.002, Math.min(0.05, Number(value) || 0.012));
  }

  setColor(value) {
    this.color = value;
  }

  setVisible(value) {
    this.visible = value;
    this.group.visible = value;
  }

  beginStroke() {
    this.endStroke();

    const material = new THREE.LineBasicMaterial({
      color: this.color,
      transparent: true,
      opacity: 0.96,
      depthTest: true
    });

    const geometry = new THREE.BufferGeometry();
    const line = new THREE.Line(geometry, material);
    line.frustumCulled = false;

    const pointsGeometry = new THREE.BufferGeometry();
    const points = new THREE.Points(
      pointsGeometry,
      new THREE.PointsMaterial({
        color: this.color,
        size: this.brushRadius * 2,
        sizeAttenuation: true
      })
    );
    points.frustumCulled = false;

    this.current = {
      points: [],
      radius: this.brushRadius,
      color: this.color,
      line,
      points
    };

    this.group.add(line, points);
  }

  addPoint(point) {
    if (!this.current) this.beginStroke();

    const points = this.current.points;
    const last = points[points.length - 1];

    if (last && last.distanceToSquared(point) < 0.004 * 0.004) {
      return;
    }

    points.push(point.clone());

    this.current.line.geometry.setFromPoints(points);
    this.current.line.geometry.attributes.position.needsUpdate = true;
    this.current.points.geometry.setFromPoints(points);
    this.current.points.geometry.attributes.position.needsUpdate = true;
  }

  endStroke() {
    if (!this.current) return;

    if (this.current.points.length >= 2) {
      this.strokes.push(this.current);
    } else {
      this.group.remove(this.current.line, this.current.points);
      this.current.line.geometry.dispose();
      this.current.line.material.dispose();
      this.current.points.geometry.dispose();
      this.current.points.material.dispose();
    }

    this.current = null;
  }

  undo() {
    this.endStroke();
    const last = this.strokes.pop();

    if (last) {
      this.group.remove(last.line, last.points);
      last.line.geometry.dispose();
      last.line.material.dispose();
      last.points.geometry.dispose();
      last.points.material.dispose();
    }
  }

  clear() {
    this.endStroke();

    for (const stroke of this.strokes) {
      this.group.remove(stroke.line, stroke.points);
      stroke.line.geometry.dispose();
      stroke.line.material.dispose();
      stroke.points.geometry.dispose();
      stroke.points.material.dispose();
    }

    this.strokes = [];
  }

  hasStrokes() {
    this.endStroke();
    return this.strokes.length > 0;
  }

  getStrokes() {
    this.endStroke();
    return this.strokes.map((stroke) => ({
      points: stroke.points.map((p) => p.clone()),
      radius: stroke.radius,
      color: stroke.color
    }));
  }

  getSummary() {
    this.endStroke();

    const points = [];
    for (const stroke of this.strokes) points.push(...stroke.points);

    let min = null;
    let max = null;

    for (const p of points) {
      if (!min) {
        min = p.clone();
        max = p.clone();
      } else {
        min.min(p);
        max.max(p);
      }
    }

    const centroid = new THREE.Vector3();
    if (points.length) {
      for (const p of points) centroid.add(p);
      centroid.multiplyScalar(1 / points.length);
    }

    return {
      strokeCount: this.strokes.length,
      pointCount: points.length,
      bounds: points.length
        ? {
            min: min.toArray().map((v) => Number(v.toFixed(4))),
            max: max.toArray().map((v) => Number(v.toFixed(4)))
          }
        : null,
      centroid: centroid.toArray().map((v) => Number(v.toFixed(4))),
      brushRadius: this.brushRadius,
      colors: [...new Set(this.strokes.map((s) => s.color))]
    };
  }
}
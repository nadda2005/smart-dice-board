/* Smart Dice Board: real 3D characters built with three.js.
   Each character is made from simple 3D shapes with cartoon (toon) shading and an ink outline,
   so it matches the comic look of the board art. window.C3D is used by index.html:
   C3D.mount(canvas, spec)  live turntable you can drag to spin
   C3D.update(spec)         rebuild the live character after a change
   C3D.snapshot(spec)       PNG data URL of the character (used for board tokens and preset cards) */
(function () {
  const T = window.THREE;
  if (!T) return;

  // three-step toon ramp, shared by every material
  const ramp = new T.DataTexture(new Uint8Array([135, 135, 135, 255, 205, 205, 205, 255, 255, 255, 255, 255]), 3, 1, T.RGBAFormat);
  ramp.minFilter = ramp.magFilter = T.NearestFilter;
  ramp.needsUpdate = true;

  const mats = {};
  function toon(col, extra) {
    const key = col + JSON.stringify(extra || {});
    if (!mats[key]) mats[key] = new T.MeshToonMaterial(Object.assign({ color: new T.Color(col), gradientMap: ramp }, extra || {}));
    return mats[key];
  }
  const INK = new T.MeshBasicMaterial({ color: 0x1a1426, side: T.BackSide });
  const GOLD = '#ffc93c';

  // mesh with an inverted-hull ink outline
  function part(geo, col, opts) {
    opts = opts || {};
    const g = new T.Group();
    const m = new T.Mesh(geo, opts.mat || toon(col, opts.extra));
    g.add(m);
    if (opts.outline !== false) {
      const o = new T.Mesh(geo, INK);
      o.scale.setScalar(1 + (opts.ol || 0.06));
      g.add(o);
    }
    if (opts.p) g.position.set(opts.p[0], opts.p[1], opts.p[2]);
    if (opts.r) g.rotation.set(opts.r[0], opts.r[1], opts.r[2]);
    if (opts.s) g.scale.set(opts.s[0], opts.s[1], opts.s[2]);
    return g;
  }
  const sph = (r, w, h) => new T.SphereGeometry(r, w || 28, h || 20);
  const cap = (r, l) => new T.CapsuleGeometry(r, l, 8, 16);
  const cyl = (rt, rb, h, n, open) => new T.CylinderGeometry(rt, rb, h, n || 28, 1, !!open);

  function shapeGeo(kind, size, depth) {
    const s = new T.Shape(), k = size;
    if (kind === 'star') {
      for (let i = 0; i < 10; i++) {
        const a = Math.PI / 2 + i * Math.PI / 5, r = i % 2 ? k * 0.45 : k;
        i ? s.lineTo(Math.cos(a) * r, Math.sin(a) * r) : s.moveTo(Math.cos(a) * r, Math.sin(a) * r);
      }
    } else if (kind === 'bolt') {
      [[0.25, 1], [-0.45, -0.05], [0, -0.05], [-0.25, -1], [0.45, 0.15], [0, 0.15], [0.25, 1]].forEach(([x, y], i) => i ? s.lineTo(x * k, y * k) : s.moveTo(x * k, y * k));
    } else if (kind === 'moon') {
      s.absarc(0, 0, k, Math.PI * 0.3, Math.PI * 1.7, false);
      s.absarc(k * 0.45, 0, k * 0.78, Math.PI * 1.62, Math.PI * 0.38, true);
    } else if (kind === 'heart') {
      s.moveTo(0, -k);
      s.bezierCurveTo(k * 1.3, -k * 0.1, k * 0.7, k * 1.1, 0, k * 0.45);
      s.bezierCurveTo(-k * 0.7, k * 1.1, -k * 1.3, -k * 0.1, 0, -k);
    } else if (kind === 'anchor') {
      s.moveTo(-k * 0.12, k); s.lineTo(k * 0.12, k); s.lineTo(k * 0.12, -k * 0.55);
      s.quadraticCurveTo(k * 0.7, -k * 0.5, k * 0.8, 0); s.lineTo(k, -k * 0.1);
      s.quadraticCurveTo(k * 0.8, -k * 1.05, 0, -k); s.quadraticCurveTo(-k * 0.8, -k * 1.05, -k, -k * 0.1);
      s.lineTo(-k * 0.8, 0); s.quadraticCurveTo(-k * 0.7, -k * 0.5, -k * 0.12, -k * 0.55); s.lineTo(-k * 0.12, k);
    } else { // diamond
      s.moveTo(0, k); s.lineTo(k * 0.7, 0); s.lineTo(0, -k); s.lineTo(-k * 0.7, 0); s.lineTo(0, k);
    }
    const g = new T.ExtrudeGeometry(s, { depth: depth || 0.08, bevelEnabled: true, bevelThickness: 0.03, bevelSize: 0.03, bevelSegments: 2 });
    g.center();
    return g;
  }

  /* ---------------------------------------------------------------- build one character */
  function build(sp) {
    const root = new T.Group(), anim = { arms: [], cape: null, wings: [], head: null, tail: null };
    const skin = sp.skin, top = sp.top, acc = sp.acc, hairC = sp.hairC;
    const body = sp.body || 'suit';

    // legs or mermaid tail
    if (body === 'tail') {
      const pts = [];
      for (let i = 0; i <= 10; i++) { const f = i / 10; pts.push(new T.Vector2(0.05 + 0.5 * Math.sin(Math.PI * (0.15 + f * 0.62)) * (1 - f * 0.55), f * 1.25)); }
      const tail = new T.Group();
      tail.add(part(new T.LatheGeometry(pts, 24), top, { ol: 0.04 }));
      [-1, 1].forEach(sd => tail.add(part(sph(0.32), acc, { p: [sd * 0.26, -0.02, 0.05], s: [1, 0.35, 0.8], r: [0.2, 0, sd * 0.6] })));
      tail.position.set(0, 0.12, 0.05);
      tail.rotation.x = -0.12;
      root.add(tail);
      anim.tail = tail;
    } else {
      const legCol = body === 'suit' || body === 'overalls' ? top : body === 'coat' ? '#3b3043' : skin;
      const shoe = body === 'suit' ? acc : body === 'dress' ? acc : '#5a3a22';
      [-1, 1].forEach(sd => {
        root.add(part(cap(0.2, 0.42), legCol, { p: [sd * 0.24, 0.62, 0] }));
        root.add(part(sph(0.27), shoe, { p: [sd * 0.25, 0.2, 0.08], s: [1, 0.72, 1.35] }));
      });
    }

    // torso
    const torsoY = 1.42;
    if (body === 'dress') {
      root.add(part(cap(0.4, 0.35), top, { p: [0, torsoY + 0.15, 0], s: [1, 1, 0.85] }));
      root.add(part(cyl(0.42, 0.95, 0.95, 32), top, { p: [0, 0.98, 0], ol: 0.03 }));
      root.add(part(new T.TorusGeometry(0.93, 0.07, 10, 40), acc, { p: [0, 0.52, 0], r: [Math.PI / 2, 0, 0], outline: false }));
      root.add(part(new T.TorusGeometry(0.42, 0.06, 10, 32), acc, { p: [0, 1.38, 0], r: [Math.PI / 2, 0, 0], outline: false }));
    } else {
      const shirt = body === 'overalls' ? acc : top;
      root.add(part(cap(0.46, 0.42), shirt, { p: [0, torsoY, 0], s: [1, 1, 0.82] }));
      if (body === 'overalls') root.add(part(new T.BoxGeometry(0.6, 0.5, 0.12), top, { p: [0, 1.5, 0.36], outline: false }));
      if (body === 'coat') root.add(part(cyl(0.47, 0.7, 0.75, 28, true), top, { p: [0, 0.95, 0], ol: 0.03, extra: { side: T.DoubleSide } }));
      if (body !== 'coat') root.add(part(new T.TorusGeometry(0.45, 0.07, 10, 36), acc, { p: [0, 1.06, 0], r: [Math.PI / 2, 0, 0], s: [1, 0.84, 1], outline: false }));
    }
    if (sp.emblem && sp.emblem !== 'none' && body !== 'tail') {
      const e = part(shapeGeo(sp.emblem, 0.2, 0.06), body === 'suit' ? acc : GOLD, { p: [0, 1.58, 0.4], ol: 0.12 });
      root.add(e);
    }
    if (body === 'tail') root.add(part(sph(0.17), acc, { p: [-0.18, 1.62, 0.34], s: [1, 0.8, 0.6] }), part(sph(0.17), acc, { p: [0.18, 1.62, 0.34], s: [1, 0.8, 0.6] }));

    // arms (pivot at shoulder so they can swing)
    const handCol = body === 'suit' ? acc : skin;
    [-1, 1].forEach(sd => {
      const arm = new T.Group();
      arm.position.set(sd * 0.52, 1.82, 0);
      arm.add(part(cap(0.14, 0.42), body === 'tail' ? skin : (body === 'overalls' ? acc : top), { p: [0, -0.32, 0] }));
      arm.add(part(sph(0.17), handCol, { p: [0, -0.66, 0.02] }));
      arm.rotation.z = sd * 0.32;
      arm.userData.base = sd * 0.32;
      arm.userData.sd = sd;
      root.add(arm);
      anim.arms.push(arm);
      if (sd === 1 && sp.hand && sp.hand !== 'none') {
        const it = handItem(sp.hand, acc);
        it.position.set(0.02, -0.72, 0.18);
        arm.add(it);
      }
    });

    // neck + head
    root.add(part(cyl(0.16, 0.18, 0.25), skin, { p: [0, 2.0, 0], outline: false }));
    const head = new T.Group();
    head.position.set(0, 2.85, 0);
    root.add(head);
    anim.head = head;
    head.add(part(sph(0.92, 36, 28), skin, { s: [1.04, 0.96, 0.98], ol: 0.04 }));
    [-1, 1].forEach(sd => head.add(part(sph(0.17), skin, { p: [sd * 0.93, -0.02, 0], s: [0.6, 1, 0.8], ol: 0.1 })));
    // face
    const eyeZ = sp.face === 'mask' ? 0.86 : 0.8;
    [-1, 1].forEach(sd => {
      head.add(part(sph(0.17), '#1b1426', { p: [sd * 0.32, 0.02, eyeZ], s: [0.78, 1.08, 0.45], outline: false, mat: new T.MeshBasicMaterial({ color: 0x1b1426 }) }));
      head.add(part(sph(0.11), sp.eyes || '#3a7bd5', { p: [sd * 0.32, -0.03, eyeZ + 0.05], s: [0.78, 1.0, 0.4], outline: false, mat: new T.MeshBasicMaterial({ color: new T.Color(sp.eyes || '#3a7bd5') }) }));
      head.add(part(sph(0.05), '#fff', { p: [sd * 0.32 + 0.05, 0.09, eyeZ + 0.1], outline: false, mat: new T.MeshBasicMaterial({ color: 0xffffff }) }));
      head.add(part(cap(0.035, 0.18), hairC === '#ffffff' ? '#cccccc' : hairC, { p: [sd * 0.33, 0.27, 0.8], r: [0, 0, Math.PI / 2 + sd * 0.15], outline: false }));
      head.add(part(sph(0.12), '#ff8fa3', { p: [sd * 0.55, -0.28, 0.68], s: [1, 0.6, 0.3], outline: false, mat: new T.MeshBasicMaterial({ color: 0xff8fa3, transparent: true, opacity: 0.55 }) }));
    });
    head.add(part(sph(0.07), skin, { p: [0, -0.14, 0.9], outline: false }));
    head.add(part(new T.TorusGeometry(0.15, 0.035, 8, 20, Math.PI), '#7a2638', { p: [0, -0.33, 0.83], r: [0.25, 0, Math.PI], outline: false, mat: new T.MeshBasicMaterial({ color: 0x7a2638 }) }));
    if (sp.face === 'mask') head.add(part(new T.CylinderGeometry(0.955, 0.955, 0.3, 40, 1, true, -1.25, 2.5), '#1a1426', { p: [0, 0.03, 0], s: [1.04, 1, 0.99], outline: false, extra: { side: T.DoubleSide } }));
    if (sp.face === 'glasses') {
      [-1, 1].forEach(sd => head.add(part(new T.TorusGeometry(0.2, 0.035, 8, 24), '#2b2b3a', { p: [sd * 0.32, 0.0, 0.88], outline: false })));
      head.add(part(cap(0.025, 0.16), '#2b2b3a', { p: [0, 0.03, 0.93], r: [0, 0, Math.PI / 2], outline: false }));
    }

    hair(head, sp.hair, hairC, sp.headwear);
    headwear(head, sp.headwear, acc, top);

    // back items
    if (sp.back === 'cape') {
      const g = new T.PlaneGeometry(1.35, 1.75, 10, 14);
      const pos = g.attributes.position;
      for (let i = 0; i < pos.count; i++) { const x = pos.getX(i), y = pos.getY(i); pos.setZ(i, -x * x * 0.35 - (0.875 - y) * 0.18); pos.setX(i, x * (0.75 + (0.875 - y) * 0.28)); }
      g.computeVertexNormals();
      g.userData.base = Float32Array.from(pos.array);
      const capeM = new T.Mesh(g, toon(sp.cape || acc, { side: T.DoubleSide }));
      const capeO = new T.Mesh(g, new T.MeshBasicMaterial({ color: 0x1a1426, side: T.BackSide }));
      capeO.scale.setScalar(1.02);
      const cg = new T.Group();
      cg.add(capeM, capeO);
      cg.position.set(0, 1.08, -0.42);
      root.add(cg);
      anim.cape = g;
    }
    if (sp.back === 'wings') {
      [-1, 1].forEach(sd => {
        const w = new T.Group();
        w.position.set(sd * 0.2, 1.75, -0.4);
        w.add(new T.Mesh(sph(0.5), new T.MeshToonMaterial({ color: new T.Color(sd < 0 ? '#bfe3ff' : '#ffc6e0'), gradientMap: ramp, transparent: true, opacity: 0.82 })));
        w.children[0].scale.set(0.95, 1.35, 0.08);
        w.children[0].position.set(sd * 0.45, 0.25, 0);
        w.children[0].rotation.z = sd * -0.5;
        w.userData.sd = sd;
        root.add(w);
        anim.wings.push(w);
      });
    }
    if (sp.back === 'pack') root.add(part(new T.BoxGeometry(0.7, 0.75, 0.32), '#8a5a2b', { p: [0, 1.5, -0.52] }));

    root.userData.anim = anim;
    return root;
  }

  function hair(head, style, c, hw) {
    if (!style || style === 'none') return;
    const hood = hw === 'bearhood' || hw === 'dinohood';
    if (hood && style !== 'hijab') return;
    if (style === 'hijab') {
      const g = new T.SphereGeometry(1.06, 36, 24, Math.PI / 2 + 0.95, Math.PI * 2 - 1.9, 0, Math.PI * 0.82);
      head.add(part(g, c, { ol: 0.02, extra: { side: T.DoubleSide } }));
      head.add(part(new T.CylinderGeometry(0.6, 0.92, 0.55, 32, 1, true), c, { p: [0, -1.0, -0.05], ol: 0.02, extra: { side: T.DoubleSide } }));
      return;
    }
    // base cap of hair
    const capG = new T.SphereGeometry(0.98, 36, 20, 0, Math.PI * 2, 0, Math.PI * 0.55);
    head.add(part(capG, c, { r: [-0.32, 0, 0], ol: 0.03 }));
    // fringe
    for (let i = -2; i <= 2; i++) head.add(part(sph(0.25), c, { p: [i * 0.27, 0.6 - Math.abs(i) * 0.04, 0.62 - Math.abs(i) * 0.08], s: [1, 0.7, 0.8], outline: false }));
    if (style === 'spiky') {
      for (let i = 0; i < 9; i++) {
        const a = -1.6 + i * 0.4;
        const sp = part(new T.ConeGeometry(0.22, 0.65, 10), c, { ol: 0.05 });
        sp.position.set(Math.sin(a) * 0.62, 0.78 + Math.cos(a) * 0.1, -0.15 + Math.cos(a * 0.5) * 0.1 - 0.15);
        sp.rotation.set(-0.5, 0, -a * 0.6);
        head.add(sp);
      }
    }
    if (style === 'long') head.add(part(cap(0.6, 0.9), c, { p: [0, -0.55, -0.42], s: [1.35, 1, 0.55], ol: 0.03 }));
    if (style === 'bun') head.add(part(sph(0.38), c, { p: [0, 0.95, -0.35] }));
    if (style === 'pony') {
      head.add(part(cap(0.22, 0.75), c, { p: [0, -0.15, -1.0], r: [0.45, 0, 0] }));
      head.add(part(sph(0.12), '#ff4d8d', { p: [0, 0.32, -0.92], outline: false }));
    }
  }

  function headwear(head, h, acc, top) {
    if (!h || h === 'none') return;
    const g = new T.Group();
    head.add(g);
    if (h === 'crown' || h === 'tiara') {
      g.position.set(0, 0.86, -0.05);
      g.rotation.x = -0.2;
      if (h === 'crown') {
        g.add(part(cyl(0.48, 0.44, 0.26, 32, true), GOLD, { ol: 0.04, extra: { side: T.DoubleSide } }));
        for (let i = 0; i < 6; i++) { const a = i / 6 * Math.PI * 2; g.add(part(new T.ConeGeometry(0.09, 0.26, 8), GOLD, { p: [Math.sin(a) * 0.46, 0.25, Math.cos(a) * 0.46], ol: 0.08 })); }
        g.add(part(sph(0.08), '#ff3d6e', { p: [0, 0.02, 0.47], outline: false }));
      } else {
        g.add(part(new T.TorusGeometry(0.5, 0.045, 8, 40), GOLD, { r: [Math.PI / 2 - 0.25, 0, 0], p: [0, -0.06, 0.12], outline: false }));
        [-0.38, 0, 0.38].forEach((x, i) => g.add(part(shapeGeo('diamond', i === 1 ? 0.17 : 0.1, 0.05), i === 1 ? '#9ad8ff' : '#ff8fc8', { p: [x, i === 1 ? 0.14 : 0.04, 0.5 - Math.abs(x) * 0.35], r: [-0.25, x * 1.2, 0], ol: 0.1 })));
      }
    }
    if (h === 'wizard') {
      g.position.set(0, 0.8, -0.05);
      g.add(part(cyl(1.15, 1.15, 0.07, 36), top, { }));
      g.add(part(new T.ConeGeometry(0.7, 1.45, 30), top, { p: [0, 0.75, -0.08], r: [-0.12, 0, 0.08], ol: 0.04 }));
      g.add(part(shapeGeo('star', 0.17, 0.04), GOLD, { p: [0.1, 0.65, 0.42], ol: 0.1 }));
    }
    if (h === 'pirate') {
      g.position.set(0, 0.78, -0.02);
      g.add(part(cyl(1.18, 1.18, 0.08, 36), '#1e1b24', { s: [1, 1, 0.75] }));
      g.add(part(sph(0.78, 32, 16), '#1e1b24', { p: [0, 0.05, 0], s: [1, 0.62, 0.9] }));
      g.add(part(new T.TorusGeometry(0.73, 0.05, 8, 40), GOLD, { p: [0, 0.06, 0], r: [Math.PI / 2, 0, 0], s: [1, 0.9, 1], outline: false }));
      g.add(part(sph(0.13), '#f4f1e6', { p: [0, 0.35, 0.62], s: [1, 1, 0.4], outline: false }));
    }
    if (h === 'explorer') {
      g.position.set(0, 0.74, -0.02);
      g.add(part(cyl(1.25, 1.25, 0.06, 36), '#c9a46b', {}));
      g.add(part(cyl(0.72, 0.8, 0.5, 32), '#c9a46b', { p: [0, 0.27, 0] }));
      g.add(part(cyl(0.81, 0.81, 0.12, 32, true), '#6b3f22', { p: [0, 0.1, 0], outline: false }));
    }
    if (h === 'goggles') {
      g.position.set(0, 0.42, 0);
      g.rotation.x = -0.35;
      g.add(part(new T.TorusGeometry(0.95, 0.06, 8, 40), '#3b2a20', { r: [Math.PI / 2, 0, 0], outline: false }));
      [-1, 1].forEach(sd => {
        g.add(part(cyl(0.2, 0.2, 0.16, 24), '#b0752f', { p: [sd * 0.3, 0.02, 0.86], r: [Math.PI / 2, 0, 0] }));
        g.add(part(sph(0.16), '#8fe3ff', { p: [sd * 0.3, 0.02, 0.95], s: [1, 1, 0.35], outline: false }));
      });
    }
    if (h === 'cap') {
      g.position.set(0, 0.32, 0);
      g.add(part(new T.SphereGeometry(1.0, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.5), acc, { r: [-0.25, 0, 0], ol: 0.03 }));
      g.add(part(cyl(0.55, 0.55, 0.05, 28, false), acc, { p: [0, 0.18, 0.95], s: [1, 1, 0.8], r: [-0.1, 0, 0] }));
    }
    if (h === 'bearhood' || h === 'dinohood') {
      const c = h === 'bearhood' ? '#9a6232' : '#3fae5a';
      g.add(part(new T.SphereGeometry(1.05, 36, 24, Math.PI / 2 + 1.05, Math.PI * 2 - 2.1, 0, Math.PI * 0.75), c, { ol: 0.03, extra: { side: T.DoubleSide } }));
      if (h === 'bearhood') [-1, 1].forEach(sd => { g.add(part(sph(0.3), c, { p: [sd * 0.7, 0.75, -0.1] })); g.add(part(sph(0.17), '#f3c9a0', { p: [sd * 0.72, 0.76, 0.06], s: [1, 1, 0.4], outline: false })); });
      else for (let i = 0; i < 5; i++) g.add(part(new T.ConeGeometry(0.15, 0.35, 8), '#ffd23f', { p: [0, 1.0 - i * 0.08, 0.15 - i * 0.32], r: [-0.4 - i * 0.25, 0, 0], ol: 0.08 }));
    }
  }

  function handItem(k, acc) {
    const g = new T.Group();
    if (k === 'wand') {
      g.add(part(cyl(0.035, 0.035, 0.9), '#f3e6ff', { p: [0, 0.35, 0], r: [0.3, 0, 0] }));
      g.add(part(shapeGeo('star', 0.2, 0.06), GOLD, { p: [0, 0.82, 0.14], ol: 0.1 }));
    }
    if (k === 'shield') {
      g.add(part(cyl(0.45, 0.45, 0.08, 32), acc, { r: [Math.PI / 2, 0, 0], p: [0.05, 0.1, 0.1] }));
      g.add(part(shapeGeo('star', 0.22, 0.05), GOLD, { p: [0.05, 0.1, 0.18], ol: 0.1 }));
    }
    if (k === 'star') g.add(part(shapeGeo('star', 0.3, 0.12), GOLD, { p: [0, 0.2, 0.1], ol: 0.08 }));
    if (k === 'lantern') {
      g.add(part(cyl(0.16, 0.2, 0.32, 8), '#ffd56b', { p: [0, -0.15, 0], extra: { emissive: new T.Color('#ff9f1c'), emissiveIntensity: 0.6 } }));
      g.add(part(cyl(0.22, 0.22, 0.06, 8), '#3a2b20', { p: [0, 0.03, 0], outline: false }));
    }
    if (k === 'telescope') g.add(part(cyl(0.07, 0.11, 0.85, 16), '#c08a3e', { p: [0, 0.2, 0.05], r: [0.9, 0, 0] }));
    return g;
  }

  /* ---------------------------------------------------------------- scenes */
  function lights(scene, rim) {
    scene.add(new T.HemisphereLight(0xffffff, 0x7a6a90, 1.35));
    const key = new T.DirectionalLight(0xffffff, 2.1); key.position.set(2, 5, 8); scene.add(key);
    const back = new T.DirectionalLight(new T.Color(rim || '#9ad8ff'), 1.6); back.position.set(-4, 3, -5); scene.add(back);
  }

  let live = null;
  function mount(canvas, spec, opts) {
    opts = opts || {};
    if (live && live.canvas !== canvas) { live.stop = true; live.renderer.dispose(); live = null; }
    if (!live) {
      const renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
      renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
      const scene = new T.Scene();
      const camera = new T.PerspectiveCamera(30, 1, 0.1, 100);
      camera.position.set(0, 2.4, 9.8);
      camera.lookAt(0, 1.95, 0);
      lights(scene, opts.rim);
      const ped = new T.Group();
      ped.add(part(cyl(1.55, 1.7, 0.32, 48), opts.ped || '#4cc9f0', { p: [0, -0.16, 0], ol: 0.02 }));
      ped.add(part(cyl(1.42, 1.42, 0.05, 48), '#ffffff', { p: [0, 0.02, 0], outline: false, extra: { transparent: true, opacity: 0.55 } }));
      scene.add(ped);
      const pivot = new T.Group();
      scene.add(pivot);
      live = { canvas, renderer, scene, camera, pivot, ped, char: null, rot: -0.35, vel: 0, drag: null, t0: performance.now(), stop: false };
      const L = live;
      canvas.style.touchAction = 'pan-y';
      canvas.addEventListener('pointerdown', e => { L.drag = { x: e.clientX, r: L.rot }; canvas.setPointerCapture(e.pointerId); });
      canvas.addEventListener('pointermove', e => { if (L.drag) { const nr = L.drag.r + (e.clientX - L.drag.x) * 0.012; L.vel = nr - L.rot; L.rot = nr; } });
      const up = () => { L.drag = null; };
      canvas.addEventListener('pointerup', up);
      canvas.addEventListener('pointercancel', up);
      const loop = () => {
        if (L.stop) return;
        if (!document.body.contains(canvas)) { L.stop = true; renderer.dispose(); if (live === L) live = null; return; }
        requestAnimationFrame(loop);
        const w = canvas.clientWidth, h = canvas.clientHeight;
        if (w && h && (canvas.width !== Math.round(w * renderer.getPixelRatio()) || canvas.height !== Math.round(h * renderer.getPixelRatio()))) {
          renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
        }
        const t = (performance.now() - L.t0) / 1000;
        if (!L.drag) { L.vel *= 0.92; L.rot += L.vel + 0.006; }
        L.pivot.rotation.y = L.rot;
        if (L.char) animate(L.char, t);
        renderer.render(scene, camera);
      };
      loop();
    }
    if (opts.ped) live.ped.children[0].children[0].material = toon(opts.ped);
    update(spec);
  }
  function update(spec) {
    if (!live) return;
    if (live.char) live.pivot.remove(live.char);
    live.char = build(spec);
    live.pivot.add(live.char);
  }
  function animate(ch, t) {
    const a = ch.userData.anim;
    ch.position.y = Math.sin(t * 2.2) * 0.05;
    if (a.head) { a.head.rotation.z = Math.sin(t * 1.3) * 0.06; a.head.rotation.x = Math.sin(t * 0.9) * 0.04; }
    a.arms.forEach(arm => { arm.rotation.z = arm.userData.base + Math.sin(t * 2.2 + arm.userData.sd) * 0.08 * arm.userData.sd; arm.rotation.x = Math.sin(t * 1.6 + arm.userData.sd) * 0.12; });
    a.wings.forEach(w => { w.rotation.y = w.userData.sd * (0.5 + Math.sin(t * 7) * 0.35); });
    if (a.tail) a.tail.rotation.z = Math.sin(t * 1.8) * 0.08;
    if (a.cape) {
      const pos = a.cape.attributes.position, b = a.cape.userData.base;
      for (let i = 0; i < pos.count; i++) { const y = b[i * 3 + 1], x = b[i * 3]; pos.setZ(i, b[i * 3 + 2] - (0.875 - y) * (0.12 + 0.1 * Math.sin(t * 3 + y * 3 + x * 2))); }
      pos.needsUpdate = true;
    }
  }

  // still picture of a character (3/4 view, transparent), cached per spec
  let snapR = null, snapS = null, snapC = null;
  const cache = {};
  function snapshot(spec, w, h) {
    w = w || 300; h = h || 360;
    const key = JSON.stringify(spec) + w + 'x' + h;
    if (cache[key]) return cache[key];
    if (!snapR) {
      const c = document.createElement('canvas');
      snapR = new T.WebGLRenderer({ canvas: c, antialias: true, alpha: true, preserveDrawingBuffer: true });
      snapS = new T.Scene();
      lights(snapS);
      snapC = new T.PerspectiveCamera(30, w / h, 0.1, 100);
    }
    snapR.setPixelRatio(1);
    snapR.setSize(w, h, false);
    snapC.aspect = w / h;
    const ch = build(spec);
    ch.rotation.y = -0.38;
    animate(ch, 0.6);
    ch.updateMatrixWorld(true);
    const bb = new T.Box3().setFromObject(ch), cy = (bb.min.y + bb.max.y) / 2, hh = (bb.max.y - bb.min.y) * 1.06, ww = (bb.max.x - bb.min.x) * 1.08;
    const tan = Math.tan(15 * Math.PI / 180), dist = Math.max(hh / (2 * tan), ww / (2 * tan * (w / h))) + 1.2;
    snapC.position.set(0, cy + 0.15, dist);
    snapC.lookAt(0, cy, 0);
    snapC.updateProjectionMatrix();
    snapS.add(ch);
    snapR.render(snapS, snapC);
    const url = snapR.domElement.toDataURL('image/png');
    snapS.remove(ch);
    cache[key] = url;
    return url;
  }

  window.C3D = { mount, update, snapshot, ready: true };
  window.dispatchEvent(new Event('c3d-ready'));
})();

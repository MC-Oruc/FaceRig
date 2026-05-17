"""Three.js line-rig preview helpers for blendshape outputs."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from facerig.models.blendshapes import BLENDSHAPE_NAMES

THREE_CDN = "https://unpkg.com/three@0.160.0/build/three.min.js"


def preview_state_hash(values: np.ndarray) -> str:
    """Return a short stable hash for preview state tracking."""

    rounded = np.round(np.asarray(values, dtype=np.float32), 4)
    return hashlib.sha1(rounded.tobytes()).hexdigest()[:10]


def create_face_preview_html(values: np.ndarray, height: int = 430) -> str:
    """Return a static 3D floating line rig shaped by blendshape values."""

    blendshape = np.clip(np.asarray(values, dtype=np.float32), 0.0, 1.0)
    state_hash = preview_state_hash(blendshape)
    data = {
        name: round(float(blendshape[index]), 5)
        for index, name in enumerate(BLENDSHAPE_NAMES)
    }
    return f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    html, body {{
      margin: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: #f7f8fa;
      font-family: Arial, sans-serif;
    }}
    #preview {{
      width: 100%;
      height: {height}px;
      position: relative;
      overflow: hidden;
      background: linear-gradient(180deg, #fafbfc 0%, #eef2f6 100%);
    }}
    #status {{
      position: absolute;
      left: 12px;
      bottom: 10px;
      color: #54606d;
      font-size: 12px;
      pointer-events: none;
    }}
    canvas {{
      display: block;
      cursor: grab;
    }}
    canvas:active {{
      cursor: grabbing;
    }}
  </style>
</head>
<body>
  <div id="preview" data-testid="facerig-3d-preview" data-state-hash="{state_hash}">
    <div id="status">static 3D blendshape rig</div>
  </div>
  <script src="{THREE_CDN}"></script>
  <script>
    const blendshape = {json.dumps(data)};
    const container = document.getElementById("preview");
    const status = document.getElementById("status");

    function value(name) {{
      return Math.max(0, Math.min(1, blendshape[name] || 0));
    }}

    function fail(message) {{
      status.textContent = message;
      status.style.color = "#a33";
    }}

    if (!window.THREE) {{
      fail("Three.js could not load");
    }} else {{
      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
      camera.position.set(0, 0.05, 5.25);

      const renderer = new THREE.WebGLRenderer({{ antialias: true, alpha: true }});
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(0x000000, 0);
      container.appendChild(renderer.domElement);

      const root = new THREE.Group();
      root.rotation.x = -0.05;
      scene.add(root);

      const grid = new THREE.GridHelper(3.2, 8, 0xc7d0d9, 0xe1e6eb);
      grid.rotation.x = Math.PI / 2;
      grid.position.z = -0.35;
      root.add(grid);

      const axisMat = new THREE.LineBasicMaterial({{ color: 0xa8b3bd, transparent: true, opacity: 0.6 }});
      line([[-1.35, 0, -0.25], [1.35, 0, -0.25]], axisMat, root);
      line([[0, -1.0, -0.25], [0, 1.0, -0.25]], axisMat, root);

      const browMat = new THREE.LineBasicMaterial({{ color: 0x334155, linewidth: 3 }});
      const eyeMat = new THREE.LineBasicMaterial({{ color: 0x0f766e, linewidth: 3 }});
      const cheekMat = new THREE.LineBasicMaterial({{ color: 0xbe185d, linewidth: 3 }});
      const noseMat = new THREE.LineBasicMaterial({{ color: 0x7c3aed, linewidth: 3 }});
      const mouthMat = new THREE.LineBasicMaterial({{ color: 0xdc2626, linewidth: 3 }});
      const pointMat = new THREE.MeshBasicMaterial({{ color: 0x111827 }});

      drawBrows(root, browMat, pointMat);
      drawEyes(root, eyeMat, pointMat);
      drawCheeks(root, cheekMat, pointMat);
      drawNose(root, noseMat, pointMat);
      drawMouth(root, mouthMat, pointMat);

      let dragging = false;
      let lastX = 0;
      let lastY = 0;
      let rotationY = 0;
      let rotationX = -0.05;

      renderer.domElement.addEventListener("pointerdown", (event) => {{
        dragging = true;
        lastX = event.clientX;
        lastY = event.clientY;
        renderer.domElement.setPointerCapture(event.pointerId);
      }});
      renderer.domElement.addEventListener("pointermove", (event) => {{
        if (!dragging) return;
        rotationY += (event.clientX - lastX) * 0.01;
        rotationX += (event.clientY - lastY) * 0.008;
        rotationX = Math.max(-0.6, Math.min(0.45, rotationX));
        lastX = event.clientX;
        lastY = event.clientY;
        render();
      }});
      renderer.domElement.addEventListener("pointerup", () => {{
        dragging = false;
      }});

      function line(points, material, parent) {{
        const geometry = new THREE.BufferGeometry().setFromPoints(
          points.map((p) => new THREE.Vector3(p[0], p[1], p[2]))
        );
        const object = new THREE.Line(geometry, material);
        parent.add(object);
        return object;
      }}

      function marker(position, scale, material, parent) {{
        const mesh = new THREE.Mesh(new THREE.SphereGeometry(scale, 16, 10), material);
        mesh.position.set(position[0], position[1], position[2]);
        parent.add(mesh);
        return mesh;
      }}

      function drawSegment(parent, material, pointMaterial, points) {{
        line(points, material, parent);
        for (const p of points) marker(p, 0.025, pointMaterial, parent);
      }}

      function drawBrows(parent, material, pointMaterial) {{
        const leftDown = value("browDownLeft");
        const rightDown = value("browDownRight");
        const innerUp = value("browInnerUp");
        const leftOuter = value("browOuterUpLeft");
        const rightOuter = value("browOuterUpRight");
        drawSegment(parent, material, pointMaterial, [
          [-0.85, 0.58 + leftOuter * 0.34, 0.0],
          [-0.45, 0.58 + innerUp * 0.30 - leftDown * 0.30, 0.13],
          [-0.18, 0.54 + innerUp * 0.34 - leftDown * 0.24, 0.05],
        ]);
        drawSegment(parent, material, pointMaterial, [
          [0.18, 0.54 + innerUp * 0.34 - rightDown * 0.24, 0.05],
          [0.45, 0.58 + innerUp * 0.30 - rightDown * 0.30, 0.13],
          [0.85, 0.58 + rightOuter * 0.34, 0.0],
        ]);
      }}

      function drawEyes(parent, material, pointMaterial) {{
        const configs = [
          [-0.5, value("eyeWideLeft"), value("eyeSquintLeft")],
          [0.5, value("eyeWideRight"), value("eyeSquintRight")],
        ];
        for (const [cx, wide, squint] of configs) {{
          const h = 0.07 + wide * 0.25 - squint * 0.12;
          const z = 0.12 + wide * 0.18;
          drawSegment(parent, material, pointMaterial, [
            [cx - 0.24, 0.22, z],
            [cx, 0.22 + h, z + 0.05],
            [cx + 0.24, 0.22, z],
            [cx, 0.22 - h * 0.55, z + 0.02],
            [cx - 0.24, 0.22, z],
          ]);
        }}
      }}

      function drawCheeks(parent, material, pointMaterial) {{
        drawSegment(parent, material, pointMaterial, [
          [-0.76, -0.08, value("cheekSquintLeft") * 0.42],
          [-0.42, -0.05 + value("cheekSquintLeft") * 0.16, value("cheekSquintLeft") * 0.46],
        ]);
        drawSegment(parent, material, pointMaterial, [
          [0.42, -0.05 + value("cheekSquintRight") * 0.16, value("cheekSquintRight") * 0.46],
          [0.76, -0.08, value("cheekSquintRight") * 0.42],
        ]);
      }}

      function drawNose(parent, material, pointMaterial) {{
        const sneer = (value("noseSneerLeft") + value("noseSneerRight")) * 0.5;
        drawSegment(parent, material, pointMaterial, [
          [0, 0.2, 0.18],
          [-0.08 - value("noseSneerLeft") * 0.12, -0.02 + sneer * 0.08, 0.33 + sneer * 0.18],
          [0.08 + value("noseSneerRight") * 0.12, -0.02 + sneer * 0.08, 0.33 + sneer * 0.18],
          [0, 0.2, 0.18],
        ]);
      }}

      function drawMouth(parent, material, pointMaterial) {{
        const smileL = value("mouthSmileLeft");
        const smileR = value("mouthSmileRight");
        const frownL = value("mouthFrownLeft");
        const frownR = value("mouthFrownRight");
        const press = (value("mouthPressLeft") + value("mouthPressRight")) * 0.5;
        const stretchL = value("mouthStretchLeft");
        const stretchR = value("mouthStretchRight");
        const upper = value("mouthUpperUp");
        const dimpleL = value("mouthDimpleLeft");
        const dimpleR = value("mouthDimpleRight");
        const leftX = -0.34 - stretchL * 0.30 - dimpleL * 0.10;
        const rightX = 0.34 + stretchR * 0.30 + dimpleR * 0.10;
        const centerY = -0.48 + upper * 0.16 - press * 0.08;
        const leftY = -0.48 + smileL * 0.28 - frownL * 0.28;
        const rightY = -0.48 + smileR * 0.28 - frownR * 0.28;
        const z = 0.22 + Math.max(smileL, smileR, stretchL, stretchR) * 0.26;
        drawSegment(parent, material, pointMaterial, [
          [leftX, leftY, z],
          [-0.18, centerY + upper * 0.10, z + 0.06],
          [0, centerY, z + 0.08],
          [0.18, centerY + upper * 0.10, z + 0.06],
          [rightX, rightY, z],
        ]);
      }}

      function resize() {{
        const widthPx = Math.max(320, container.clientWidth);
        const heightPx = Math.max(320, container.clientHeight);
        renderer.setSize(widthPx, heightPx, false);
        camera.aspect = widthPx / heightPx;
        camera.updateProjectionMatrix();
        render();
      }}

      function render() {{
        root.rotation.y = rotationY;
        root.rotation.x = rotationX;
        renderer.render(scene, camera);
      }}

      window.addEventListener("resize", resize);
      resize();
      render();
    }}
  </script>
</body>
</html>"""

/* ── FaceRig Presentation Engine ── */
(function () {
  'use strict';

  /* ── State ── */
  let currentSlide = 0;
  let totalSlides = 0;
  let isTransitioning = false;
  let meshViewerInitialized = false;

  /* ── Particle Background ── */
  function initParticles() {
    const canvas = document.getElementById('particles-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let particles = [];
    const COUNT = 100;
    
    let mouse = { x: -1000, y: -1000 };
    window.addEventListener('mousemove', (e) => {
      mouse.x = e.clientX;
      mouse.y = e.clientY;
    });
    window.addEventListener('mouseout', () => {
      mouse.x = -1000;
      mouse.y = -1000;
    });

    function resize() {
      canvas.width = window.innerWidth;
      canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    for (let i = 0; i < COUNT; i++) {
      particles.push({
        x: Math.random() * canvas.width,
        y: Math.random() * canvas.height,
        r: Math.random() * 2 + 0.5,
        vx: (Math.random() - 0.5) * 0.4,
        vy: (Math.random() - 0.5) * 0.4,
        baseAlpha: Math.random() * 0.35 + 0.1,
      });
    }

    function draw() {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      for (const p of particles) {
        // Move
        p.x += p.vx; p.y += p.vy;
        
        // Wrap
        if (p.x < 0) p.x = canvas.width;
        if (p.x > canvas.width) p.x = 0;
        if (p.y < 0) p.y = canvas.height;
        if (p.y > canvas.height) p.y = 0;
        
        // Mouse Repel
        const dxMouse = p.x - mouse.x;
        const dyMouse = p.y - mouse.y;
        const distMouse = Math.sqrt(dxMouse * dxMouse + dyMouse * dyMouse);
        if (distMouse < 180) {
          const force = (180 - distMouse) / 180;
          p.x += (dxMouse / distMouse) * force * 1.5;
          p.y += (dyMouse / distMouse) * force * 1.5;
        }

        // Draw particle
        let alpha = p.baseAlpha;
        if (distMouse < 200) alpha += 0.3; // Glow near mouse
        
        const isLightMode = document.body.classList.contains('light-mode');
        const colorBase = isLightMode ? '0, 145, 179' : '0, 212, 255';
        
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(${colorBase}, ${Math.min(alpha, 1)})`;
        ctx.fill();
      }
      
      // Connections
      for (let i = 0; i < particles.length; i++) {
        for (let j = i + 1; j < particles.length; j++) {
          const dx = particles[i].x - particles[j].x;
          const dy = particles[i].y - particles[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < 130) {
            const isLightMode = document.body.classList.contains('light-mode');
            const colorBase = isLightMode ? '0, 145, 179' : '0, 212, 255';
            
            ctx.beginPath();
            ctx.moveTo(particles[i].x, particles[i].y);
            ctx.lineTo(particles[j].x, particles[j].y);
            ctx.strokeStyle = `rgba(${colorBase}, ${0.05 * (1 - dist / 130)})`;
            ctx.lineWidth = 0.6;
            ctx.stroke();
          }
        }
      }
      requestAnimationFrame(draw);
    }
    draw();
  }

  /* ── Slide Navigation ── */
  function goToSlide(index) {
    if (isTransitioning || index < 0 || index >= totalSlides || index === currentSlide) return;
    isTransitioning = true;
    const slides = document.querySelectorAll('.slide');
    const oldSlide = slides[currentSlide];
    const newSlide = slides[index];

    if (index > currentSlide) {
      oldSlide.classList.remove('active');
      oldSlide.classList.add('exit-up');
    } else {
      oldSlide.classList.remove('active');
    }

    setTimeout(() => {
      oldSlide.classList.remove('exit-up');
      newSlide.classList.add('active');
      currentSlide = index;
      updateNav();
      triggerSlideAnimations(newSlide);
      setTimeout(() => { isTransitioning = false; }, 400);
    }, 150);
  }

  function nextSlide() { goToSlide(currentSlide + 1); }
  function prevSlide() { goToSlide(currentSlide - 1); }

  function updateNav() {
    const counter = document.getElementById('slide-counter');
    const progress = document.getElementById('progress-fill');
    const prevBtn = document.getElementById('btn-prev');
    const nextBtn = document.getElementById('btn-next');
    if (counter) counter.textContent = `${currentSlide + 1} / ${totalSlides}`;
    if (progress) progress.style.width = `${((currentSlide + 1) / totalSlides) * 100}%`;
    if (prevBtn) prevBtn.disabled = currentSlide === 0;
    if (nextBtn) nextBtn.disabled = currentSlide === totalSlides - 1;
  }

  function triggerSlideAnimations(slide) {
    // Animate blendshape bars if present
    const bars = slide.querySelectorAll('.bs-bar-fill');
    bars.forEach(bar => {
      const target = bar.dataset.value || '0';
      setTimeout(() => { bar.style.width = target + '%'; }, 300);
    });
    // Init 3D viewer if on that slide
    if (slide.querySelector('#mesh-viewer') && !meshViewerInitialized) {
      initMeshViewer();
    }
  }

  /* ── 3D Mesh Viewer (Three.js) ── */
  function initMeshViewer() {
    const container = document.getElementById('mesh-viewer');
    if (!container || typeof THREE === 'undefined') return;
    meshViewerInitialized = true;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x0c0c1d);

    const camera = new THREE.PerspectiveCamera(35, container.clientWidth / container.clientHeight, 0.1, 100);
    camera.position.set(0, 0.1, 0.55);

    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.2;
    container.appendChild(renderer.domElement);

    // Lights
    const ambientLight = new THREE.AmbientLight(0x404060, 0.6);
    scene.add(ambientLight);
    const keyLight = new THREE.DirectionalLight(0x00d4ff, 1.2);
    keyLight.position.set(2, 3, 4);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0xa855f7, 0.5);
    fillLight.position.set(-2, 1, -2);
    scene.add(fillLight);
    const rimLight = new THREE.DirectionalLight(0xe040fb, 0.4);
    rimLight.position.set(0, -1, -3);
    scene.add(rimLight);

    // OrbitControls
    let controls;
    if (typeof THREE.OrbitControls !== 'undefined') {
      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.05;
      controls.autoRotate = true;
      controls.autoRotateSpeed = 1.5;
      controls.target.set(0, 0.05, 0);
      controls.minDistance = 0.3;
      controls.maxDistance = 2;
    }

    // Load GLB
    if (typeof THREE.GLTFLoader !== 'undefined') {
      const loader = new THREE.GLTFLoader();
      loader.load('assets/ARKitMesh.glb', (gltf) => {
        const model = gltf.scene;
        // Auto-center and scale
        const box = new THREE.Box3().setFromObject(model);
        const center = box.getCenter(new THREE.Vector3());
        const size = box.getSize(new THREE.Vector3());
        const maxDim = Math.max(size.x, size.y, size.z);
        const scale = 0.35 / maxDim;
        model.scale.setScalar(scale);
        model.position.sub(center.multiplyScalar(scale));
        model.position.y -= 0.02;

        // Add wireframe overlay
        model.traverse((child) => {
          if (child.isMesh) {
            child.material = new THREE.MeshStandardMaterial({
              color: 0x1a1a3a,
              metalness: 0.3,
              roughness: 0.6,
            });
            const wireGeo = new THREE.WireframeGeometry(child.geometry);
            const wireMat = new THREE.LineBasicMaterial({
              color: 0x00d4ff,
              transparent: true,
              opacity: 0.12,
            });
            const wireframe = new THREE.LineSegments(wireGeo, wireMat);
            child.add(wireframe);
          }
        });
        scene.add(model);
      }, undefined, (err) => {
        console.warn('GLB load error:', err);
      });
    }

    function animate() {
      requestAnimationFrame(animate);
      if (controls) controls.update();
      renderer.render(scene, camera);
    }
    animate();

    window.addEventListener('resize', () => {
      camera.aspect = container.clientWidth / container.clientHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(container.clientWidth, container.clientHeight);
    });
  }

  /* ── Animated Counter ── */
  function animateCounters(slide) {
    const counters = slide.querySelectorAll('.counter');
    counters.forEach(el => {
      const target = parseFloat(el.dataset.target);
      const suffix = el.dataset.suffix || '';
      const duration = 1500;
      const start = performance.now();
      function tick(now) {
        const t = Math.min((now - start) / duration, 1);
        const ease = 1 - Math.pow(1 - t, 3);
        const val = Number.isInteger(target)
          ? Math.round(ease * target)
          : (ease * target).toFixed(target < 1 ? 6 : 2);
        el.textContent = val + suffix;
        if (t < 1) requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
  }

  /* ── Keyboard & Touch ── */
  function initControls() {
    document.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {
        e.preventDefault(); nextSlide();
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault(); prevSlide();
      } else if (e.key === 'Home') {
        e.preventDefault(); goToSlide(0);
      } else if (e.key === 'End') {
        e.preventDefault(); goToSlide(totalSlides - 1);
      }
    });

    // Swipe support
    let touchStartX = 0;
    document.addEventListener('touchstart', (e) => {
      touchStartX = e.changedTouches[0].screenX;
    });
    document.addEventListener('touchend', (e) => {
      const dx = e.changedTouches[0].screenX - touchStartX;
      if (Math.abs(dx) > 60) {
        dx < 0 ? nextSlide() : prevSlide();
      }
    });

    // Nav buttons
    document.getElementById('btn-prev')?.addEventListener('click', prevSlide);
    document.getElementById('btn-next')?.addEventListener('click', nextSlide);
  }

  /* ── MutationObserver for slide activation ── */
  function observeSlides() {
    const slides = document.querySelectorAll('.slide');
    const observer = new MutationObserver((mutations) => {
      for (const m of mutations) {
        if (m.target.classList.contains('active')) {
          animateCounters(m.target);
        }
      }
    });
    slides.forEach(s => observer.observe(s, { attributes: true, attributeFilter: ['class'] }));
  }

  /* ── Init ── */
  function init() {
    const slides = document.querySelectorAll('.slide');
    totalSlides = slides.length;
    if (totalSlides > 0) slides[0].classList.add('active');
    updateNav();
    initParticles();
    initControls();
    observeSlides();
    
    // Theme Toggle
    const themeBtn = document.getElementById('theme-toggle');
    if (themeBtn) {
      themeBtn.addEventListener('click', () => {
        document.body.classList.toggle('light-mode');
        themeBtn.textContent = document.body.classList.contains('light-mode') ? '☀️' : '🌙';
        if (typeof window.updateChartTheme === 'function') {
          window.updateChartTheme();
        }
      });
    }

    // Hide key hint after first navigation
    document.addEventListener('keydown', () => {
      const hint = document.querySelector('.key-hint');
      if (hint) hint.style.opacity = '0';
    }, { once: true });
    // Trigger initial slide animations
    if (slides[0]) {
      triggerSlideAnimations(slides[0]);
      animateCounters(slides[0]);
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})();

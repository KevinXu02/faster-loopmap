/* The study is a real point cloud, sampled once by web/orbit.py.
 * All views use the same points. Dragging changes the 3D camera transform.
 */
(() => {
  'use strict';
  const host = document.querySelector('#orbit');
  const data = window.loopMapStudy;
  if (!host || !data) return;

  const canvas = document.createElement('canvas');
  canvas.tabIndex = 0;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `${data.scene} reconstructed from ${data.views} views. Drag or use the arrow keys to orbit. Click or press Space to pause. Home resets the view.`);
  host.append(canvas);
  const ctx = canvas.getContext('2d', {alpha: true});
  if (!ctx) return;

  // Three 16-bit channels per point, each holding a coordinate and a color.
  const bytes = atob(data.points);
  const n = bytes.length / 6;
  const points = new Float32Array(3*n);
  const colors = new Uint32Array(n);
  const nativeLE = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  for (let i=0; i<n; i++) {
    let rgb = nativeLE ? 0xff000000 : 0xff;
    for (let j=0; j<3; j++) {
      const k = i*3+j;
      const word = bytes.charCodeAt(k*2) | (bytes.charCodeAt(k*2+1) << 8);
      points[k] = ((word >> 6) - 512) / data.quantization;
      const channel = ((word & 63) << 2) + 2;
      rgb |= channel << (8 * (nativeLE ? j : 3-j));
    }
    colors[i] = rgb;
  }

  let w, h, frame, pixels, zbuf;
  const home = [.62,.47];
  let [yaw,tilt] = home;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  let moving = !reduced.matches, visible = false, phase = 0;
  let timer = 0, last = 0, pointer;

  function render() {
    const a = yaw + .23*Math.sin(phase), b = tilt + .035*Math.sin(2*phase);
    const c = Math.cos(a), s = Math.sin(a), u = Math.cos(b), v = Math.sin(b);
    const scale = Math.min(w/5.2,h/(2.51*u+4.88*v+.16));
    const cx = w/2, cy = h*.515;
    pixels.fill(0);
    zbuf.fill(-Infinity);

    // Orthographic projection and front-most splat visibility. A fixed
    // internal resolution keeps the screen density stable across devices.
    for (let i=0,j=0; i<n; i++,j+=3) {
      const x = points[j], y = points[j+1], z = points[j+2];
      const far = s*x+c*y;
      const px = (cx + scale*(c*x-s*y)) | 0;
      const py = (cy - scale*(v*far+u*z)) | 0;
      if (px<2 || py<2 || px>=w-2 || py>=h-2) continue;
      const d = v*z-u*far;
      const color = colors[i];
      const start = (py-2)*w+px;
      for (let off=start; off<=start+4*w; off+=w) {
        const r = off===start || off===start+4*w ? 1 : 2;
        for (let p=off-r; p<=off+r; p++) {
          if (zbuf[p]<d) {
            zbuf[p]=d;
            pixels[p]=color;
          }
        }
      }
    }
    ctx.putImageData(frame,0,0);

    // Overlay selected predicted cameras in their actual positions.
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    for (const camera of data.cameras) {
      const q = camera.map(([x,y,z])=>[cx+scale*(c*x-s*y),cy-scale*(v*(s*x+c*y)+u*z)]);
      ctx.beginPath();
      for (let j=1; j<=4; j++) {
        ctx.moveTo(...q[0]);
        ctx.lineTo(...q[j]);
        ctx.lineTo(...q[j%4+1]);
      }
      ctx.strokeStyle = 'rgba(255,255,255,.8)';
      ctx.lineWidth = w*.0048;
      ctx.stroke();
      ctx.strokeStyle = 'rgba(14,74,206,.87)';
      ctx.lineWidth = w*.00165;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(...q[0], w*.0034, 0, Math.PI*2);
      ctx.fillStyle = '#154cc4';
      ctx.fill();
    }
  }

  function tick(t) {
    if (t-last >= 40) {
      phase += Math.min(80,t-last)*.00038;
      last = t;
      render();
    }
    timer = requestAnimationFrame(tick);
  }

  function refresh() {
    cancelAnimationFrame(timer);
    if (!visible || document.hidden) return;
    render();
    if (!pointer && moving) {
      last=performance.now();
      timer=requestAnimationFrame(tick);
    }
  }

  function fit() {
    const size = canvas.getBoundingClientRect();
    if (!size.width || !size.height) return;
    w = canvas.width = Math.min(902, Math.max(635, Math.round(size.width*1.55)));
    h = canvas.height = Math.round(w*size.height/size.width);
    frame = ctx.createImageData(w,h);
    pixels = new Uint32Array(frame.data.buffer);
    zbuf = new Float32Array(w*h);
    refresh();
  }

  function turn(x,y) {
    yaw=x;
    tilt=Math.max(.08,Math.min(1.42,y));
    refresh();
  }
  function reset() {
    phase=0;
    moving=!reduced.matches;
    turn(...home);
  }
  canvas.addEventListener('pointerdown',e=>{
    if (!e.isPrimary || e.button!==0) return;
    canvas.setPointerCapture(e.pointerId);
    pointer={x:e.clientX,y:e.clientY,yaw,tilt,id:e.pointerId};
    refresh();
  });
  canvas.addEventListener('pointermove',e=>{
    if (e.pointerId!==pointer?.id) return;
    const dx=e.clientX-pointer.x, dy=e.clientY-pointer.y;
    if (Math.abs(dx)+Math.abs(dy)>4) pointer.drag=true;
    if (pointer.drag) turn(pointer.yaw+dx*4/canvas.clientWidth,pointer.tilt+dy*2/canvas.clientHeight);
  });
  for (const ev of ['pointerup','lostpointercapture']) {
    canvas.addEventListener(ev,e=>{
      if (e.pointerId!==pointer?.id) return;
      if (!pointer.drag && ev==='pointerup') moving=!moving;
      pointer=undefined;
      refresh();
    });
  }
  canvas.addEventListener('dblclick',reset);
  canvas.addEventListener('keydown',e=>{
    if (e.key==='ArrowRight') turn(yaw+.12,tilt);
    else if (e.key==='ArrowLeft') turn(yaw-.12,tilt);
    else if (e.key==='ArrowDown') turn(yaw,tilt+.1);
    else if (e.key==='ArrowUp') turn(yaw,tilt-.1);
    else if (e.key==='Home') reset();
    else if (e.key===' ') { moving=!moving; refresh(); }
    else return;
    e.preventDefault();
  });
  reduced.addEventListener('change',()=>{moving=!reduced.matches; refresh();});
  document.addEventListener('visibilitychange',refresh);
  fit();
  new ResizeObserver(fit).observe(host);
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    refresh();
  }).observe(host);
})();

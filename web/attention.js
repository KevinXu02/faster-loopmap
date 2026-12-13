// Three color channels store the all-head average and heads 8 and 5.
// The numeric readout uses the separately exported probabilities.
(() => {
  const root = document.querySelector("#attention");
  const el = id => root.querySelector("#att-" + id);
  const source = el("source"), dest = el("dest");
  const scene = el("scene");
  const heads = root.querySelectorAll(".att-heads button");
  const modes = root.querySelectorAll("[data-map]");
  const steps = root.querySelectorAll(".att-steps button");
  const cache = new Map(), requests = new Map();
  let mode = "photo", step = 4, current, generation = 0, hidden = false;
  let selected = 0, square = 1, matrix, matrixKey;

  const makeCanvas = (width, height) => {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    return canvas;
  };

  async function loadImage(url) {
    const img = new Image();
    img.src = url;
    await img.decode();
    return img;
  }

  async function decode(png) {
    const img = await loadImage("data:image/png;base64," + png);
    const ctx = makeCanvas(img.width, img.height).getContext("2d");
    ctx.drawImage(img, 0, 0);
    return ctx.getImageData(0, 0, img.width, img.height).data;
  }

  window.LoopMapAttention = (key, data) => requests.get(key)?.(data);

  function load(scene, key) {
    if (!cache.has(key)) {
      const fetchData = new Promise((resolve, reject) => {
        const script = document.createElement("script");
        script.src = "attention-" + key + ".js?v=maps";
        requests.set(key, data => { requests.delete(key); resolve(data); });
        script.onload = script.onerror = () => {
          script.remove();
          if (requests.delete(key)) reject(new Error("Missing capture " + key));
        };
        document.head.appendChild(script);
      });
      const pending = fetchData.then(async data => {
        const [photo, matrix, left, right] = await Promise.all([
          decode(data.photo), decode(data.matrix),
          loadImage("attention-" + scene + "-0.webp"),
          loadImage("attention-" + scene + "-1.webp"),
        ]);
        return {...data, photo, matrix, left, right, scene, key};
      });
      cache.set(key, pending.catch(error => {
        cache.delete(key);
        throw error;
      }));
    }
    return cache.get(key);
  }

  // A common logarithmic scale for every matrix. Photos use the peak
  // in the second image as the high end of the color ramp.
  const palette = [[13,20,45],[53,41,111],[132,48,115],[216,68,69],
                   [255,138,53],[255,221,86],[255,255,208]];
  const ramp = Array.from({length:256}, (_, i) => {
    const t = i / 255 * (palette.length - 1);
    const j = Math.min(Math.floor(t), palette.length - 2);
    return palette[j].map((v, k) => Math.round(v + (palette[j+1][k] - v) * (t - j)));
  });
  root.querySelector(".att-gradient").style.background =
    "linear-gradient(90deg," + palette.map(c => "rgb(" + c + ")").join(",") + ")";

  function frame(ctx, x, y, size, color) {
    ctx.lineWidth = 5;
    ctx.strokeStyle = "#122039";
    ctx.strokeRect(x, y, size, size);
    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.strokeRect(x, y, size, size);
  }

  function reset(canvas, width, height) {
    canvas.width = width;
    canvas.height = height;
    return canvas.getContext("2d");
  }

  function drawPhoto(d, channel) {
    const {width:w, height:h} = d;
    const W = w * 16, H = h * 16;
    const a = reset(source, W, H), b = reset(dest, W, H);
    a.drawImage(d.left, 0, 0);
    b.drawImage(d.right, 0, 0);
    const x = selected % w, y = Math.floor(selected / w);
    frame(a, x*16, y*16, 16, "#59fff6");
    const peak = d.peak[channel][selected];
    if (!hidden) {
      const tiles = makeCanvas(w, h), ctx = tiles.getContext("2d");
      const overlay = ctx.createImageData(w, h);
      for (let i = 0; i < w*h; i++) {
        const v = d.photo[(selected*w*h+i)*4+channel];
        overlay.data.set(ramp[v], 4*i);
        overlay.data[4*i+3] = (v < 90 ? 124 - v/2 : 80 + (v - 90)*0.84);
      }
      ctx.putImageData(overlay, 0, 0);
      b.imageSmoothingEnabled = false;
      b.drawImage(tiles, 0, 0, W, H);
      frame(b, peak%w*16, Math.floor(peak/w)*16, 16, "#fff8ab");
    }
    const probability = d.mass[channel][selected] * 100;
    const mass = probability < 0.01 ? "&lt;0.01" : probability.toFixed(2);
    const top = (d.top[channel][selected] * 100).toFixed(1);
    el("readout").innerHTML = "The selected patch assigns <b>" + mass +
      "%</b> of its attention to patches in photo 2." +
      (hidden ? "" : " The brightest color marks the highest weight in this photo.") +
      " Across all 16 photos, the top <b>" + d.blocks + " of " + (w*h/8) +
      " blocks</b> received <b>" + top + "%</b> of its patch attention.";
    source.setAttribute("aria-label", "Photo 1, patch in column " + (x+1) +
      " and row " + (y+1) + ". Select a patch by tapping or using arrow keys.");
    dest.setAttribute("aria-label", "Photo 2, strongest response in column " +
      (peak%w+1) + " and row " + (Math.floor(peak/w)+1));
  }

  function drawMatrix(d, channel) {
    const size = d.width * d.height + 32;
    const side = size / 16;
    const id = d.key + "-" + channel;
    if (matrixKey !== id) {
      matrixKey = id;
      matrix = makeCanvas(size, size);
      const ctx = matrix.getContext("2d");
      const data = ctx.createImageData(size, size);
      for (let i = 0; i < size*size; i++) {
        data.data.set(ramp[d.matrix[4*i+channel]], 4*i);
        data.data[4*i+3] = 255;
      }
      ctx.putImageData(data, 0, 0);
    }
    const a = reset(source, size, size), b = reset(dest, size, size);
    a.drawImage(matrix, 0, 0);
    a.fillStyle = "#d2deff66";
    for (let i = 1; i < 16; i++) {
      a.fillRect(i*side, 0, 1, size);
      a.fillRect(0, i*side, size, 1);
    }
    const x = square%16, y = Math.floor(square/16);
    frame(a, x*side+1, y*side+1, side-2, "#59fff6");
    b.imageSmoothingEnabled = false;
    b.drawImage(matrix, x*side, y*side, side, side, 0, 0, size, size);
    b.fillStyle = "#ffffffaa";
    b.fillRect(32, 0, 1, size);
    b.fillRect(0, 32, size, 1);
    const pair = "Photo " + (y+1) + " looking at photo " + (x+1);
    el("right").textContent = pair;
    el("readout").innerHTML = "Select a photo pair to inspect its attention matrix. Rows represent queries and columns represent keys. The first two entries on each axis group the camera and register tokens separately. Each remaining entry covers 16 patches. Color shows the maximum attention weight in each cell on a fixed log scale.";
    source.setAttribute("aria-label", "16 by 16 photo pairs. " + pair +
      ". Choose another pair by tapping or using arrow keys.");
    dest.setAttribute("aria-label", "Attention matrix detail. " + pair);
  }

  function draw() {
    if (!current) return;
    const photo = mode === "photo";
    const channel = Number(root.querySelector(".att-heads [aria-pressed=true]").dataset.channel);
    el("left").textContent = photo ? "Select a patch in photo 1" : "All 16 photos · pick a square";
    el("toggle").hidden = !photo;
    if (photo) {
      el("right").textContent = hidden ? "Photo 2" : "Attention on photo 2";
      drawPhoto(current, channel);
    } else {
      drawMatrix(current, channel);
    }
  }

  async function update() {
    const version = ++generation;
    const key = scene.value + "-" + step;
    el("display").setAttribute("aria-busy", "true");
    el("loading").textContent = "Loading attention weights…";
    el("loading").hidden = false;
    try {
      const next = await load(scene.value, key);
      if (version !== generation) return;
      if (current?.scene !== next.scene) {
        selected = next.start;
        square = 1;
      }
      current = next;
      draw();
      el("loading").hidden = true;
      el("display").setAttribute("aria-busy", "false");
      root.dataset.capture = key;
    } catch (error) {
      if (version === generation) {
        el("loading").textContent = "This capture could not load. Choose another iteration to retry.";
      }
    }
  }

  function pick(x, y) {
    if (!current) return;
    const photo = mode === "photo";
    const w = photo ? current.width : 16, h = photo ? current.height : 16;
    const col = Math.min(w-1, Math.max(0, Math.floor(x)));
    const row = Math.min(h-1, Math.max(0, Math.floor(y)));
    if (photo) selected = col + row*w;
    else square = col + row*w;
    draw();
  }

  function point(e) {
    if (!current) return;
    const box = source.getBoundingClientRect();
    const photo = mode === "photo";
    pick((e.clientX-box.left) / box.width * (photo ? current.width : 16),
         (e.clientY-box.top) / box.height * (photo ? current.height : 16));
  }
  source.addEventListener("click", point);
  source.addEventListener("pointermove", event => {
    if (event.buttons === 1 && event.pointerType === "mouse") point(event);
  });
  source.addEventListener("keydown", event => {
    const delta = {ArrowLeft:[-1,0], ArrowRight:[1,0], ArrowUp:[0,-1], ArrowDown:[0,1]}[event.key];
    if (!current || !delta) return;
    event.preventDefault();
    const w = mode === "photo" ? current.width : 16;
    const pos = mode === "photo" ? selected : square;
    pick(pos%w + delta[0], Math.floor(pos/w) + delta[1]);
  });

  scene.onchange = update;
  heads.forEach(button => button.onclick = () => {
    heads.forEach(b => b.setAttribute("aria-pressed", String(button === b)));
    draw();
  });
  el("toggle").onclick = event => {
    hidden = !hidden;
    event.currentTarget.textContent = hidden ? "Show colors" : "Hide colors";
    event.currentTarget.setAttribute("aria-pressed", String(hidden));
    draw();
  };
  modes.forEach(button => button.onclick = () => {
    mode = button.dataset.map;
    modes.forEach(b => b.setAttribute("aria-pressed", String(button === b)));
    draw();
  });
  steps.forEach(button => button.onclick = () => {
    step = Number(button.textContent);
    steps.forEach(b => b.setAttribute("aria-pressed", String(button === b)));
    update();
  });

  const observer = new IntersectionObserver(entries => {
    if (entries.some(e => e.isIntersecting)) {
      observer.disconnect();
      update();
    }
  }, {rootMargin:"650px"});
  observer.observe(root);
})();

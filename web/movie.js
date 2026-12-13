/* Keep the native scrubber seekable even when a host ignores byte ranges. */
(() => {
  'use strict';
  const video = document.getElementById('movie');
  const cover = document.getElementById('movie-play');
  const nav = document.querySelector('.movie-nav');
  const track = nav.querySelector('.movie-chapters');
  const sourceTag = video.querySelector('source');
  const url = sourceTag.src;
  const starts = MEASURED.chapters;
  const names = ['KITTI', 'New York', 'Berlin', 'Court', 'Speedup'];
  let loading = false, playRequested = false, local = null;

  function seek(time) {
    if (!Number.isFinite(video.duration)) return;
    video.currentTime = Math.max(0, Math.min(time, video.duration));
  }
  for (const button of nav.querySelectorAll('[data-skip]')) {
    button.addEventListener('click', () => seek(video.currentTime + Number(button.dataset.skip)));
  }
  const chapters = starts.map((start, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = names[i];
    button.setAttribute('aria-label', 'Jump to ' + names[i]);
    button.addEventListener('click', () => seek(start));
    track.append(button);
    return button;
  });
  function updateChapter() {
    const current = starts.findLastIndex(t => t <= video.currentTime + 0.00001);
    chapters.forEach((button, i) => button.setAttribute('aria-current', String(i === current)));
  }
  video.addEventListener('timeupdate', updateChapter);
  video.addEventListener('seeked', updateChapter);
  video.addEventListener('loadedmetadata', () => {
    nav.hidden = false;
    updateChapter();
  });

  async function source() {
    if (!/^https?:$/.test(location.protocol)) return url;
    // If the server honors Range, let the browser stream the MP4 normally.
    // A 200 here already contains the entire movie. Reuse that single transfer
    // as a seekable file instead of issuing media requests the host will ignore.
    let response = await fetch(url, {headers:{Range:'bytes=0-1'}});
    if (response.status === 206 && /^bytes 0-1\//i.test(response.headers.get('Content-Range') || '')) {
      return url;
    }
    if (response.status !== 200) response = await fetch(url);
    if (!response.ok) return url;
    const bytes = await response.blob();
    local = URL.createObjectURL(bytes.slice(0, bytes.size, 'video/mp4'));
    return local;
  }

  function release() {
    if (local) URL.revokeObjectURL(local);
    local = null;
  }
  // A host may restrict blob playback. Preserve ordinary video playback there.
  video.addEventListener('error', () => {
    if (!local) return;
    release();
    video.src = url;
  });
  window.addEventListener('pagehide', e => { if (!e.persisted) release(); });

  async function prepare() {
    if (loading) return;
    loading = true;
    const src = await source().catch(() => url);
    video.src = src;
    video.preload = 'metadata';
    video.controls = true;
    cover.hidden = true;
    if (playRequested && !video.hidden) video.play().catch(() => {});
  }
  // Leave the HTML source for visitors without JS. Otherwise attach just the
  // selected URL, even if the user presses play before the probe completes.
  sourceTag.remove();
  video.controls = false;
  video.load();
  cover.hidden = false;
  cover.addEventListener('click', () => {
    playRequested = !playRequested;
    cover.textContent = playRequested ? 'Loading video…' : 'Play video';
    prepare();
  });
  if ('IntersectionObserver' in window && location.protocol !== 'file:') {
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      prepare();
    }, {rootMargin:'320px 0px'});
    observer.observe(video);
  } else {
    prepare();
  }
})();

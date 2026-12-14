"use strict";
(() => {
  const byId = id => document.getElementById(id);
  const toc = document.querySelector('.toc');
  document.addEventListener('click', e => {
    if (!toc.contains(e.target) || e.target.closest('a')) toc.open = false;
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && toc.open) {
      toc.open = false;
      toc.querySelector('summary').focus();
    }
  });
  const bar = document.querySelector('.reading');
  const progress = () => {
    const travel = document.documentElement.scrollHeight - innerHeight;
    bar.style.transform = 'scaleX(' + Math.min(1, scrollY / Math.max(1, travel)) + ')';
  };
  window.addEventListener('scroll', progress, {passive:true});
  window.addEventListener('resize', progress);
  progress();
  const first = SCALING.points[0], last = SCALING.points.at(-1);
  const ratio = n => n.toFixed(2) + '×';
  byId('scale-finding').textContent =
    'Reconstruction was ' + ratio(first.speedup) + ' faster at ' + first.views +
    ' views and ' + ratio(last.speedup) + ' faster at ' + last.views + ' views.';
  const names = {study:'Berlin study',nyc_living_room:'NYC living room',ai_031_008:'Fountain court'};
  const ds = {eth3d:'ETH3D',scannetppv2:'ScanNet++ v2',tav2_wb:'TartanAir v2 WB'};
  const choose = byId('case');
  const cases = MEASURED.cases;
  for (const [i, r] of cases.entries()) {
    choose.add(new Option(names[r.scene]+' · '+r.views+' views',i,r.views===96,r.views===96));
  }
  const radios = [...document.querySelectorAll('[data-scope]')];
  let scope = 'first_s';
  function draw() {
    const row=cases[Number(choose.value)];
    const keys=['adaptive','native','fused'];
    const seconds = keys.map(m => scope==='cold' && m==='fused' ? row.cold : row[m][scope==='cold'?'first_s':scope]);
    const max=Math.max(...seconds);
    for (const [i,key] of keys.entries()) {
      byId('m-'+key).style.width=(100*seconds[i]/max)+'%';
      byId('t-'+key).textContent=seconds[i].toFixed(2)+' s';
    }
    byId('gain').textContent = (seconds[0]/seconds[2]).toFixed(2)+'× vs LoopMap';
    byId('gain').style.color=seconds[0]<seconds[2]?'var(--orange)':'var(--blue)';
    byId('case-passes').textContent = keys.map(m=>row[m].passes).join(' / ')+' iterations, in bar order';
    radios.forEach(r=>r.setAttribute('aria-pressed',String(r.dataset.scope===scope)));
  }
  for (const r of radios) r.addEventListener('click',()=>{scope=r.dataset.scope;draw();});
  choose.addEventListener('change',draw);
  draw();
  const signed = x => (x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(3);
  byId('rows').innerHTML=MEASURED.table.map(r=>
    '<tr><th scope="row">'+ds[r.ds]+'<small>'+r.n+' scenes</small></th><td>'+signed(r.auc)+'</td><td>'+signed(r.depth)+'</td><td>'+signed(r.xyz)+'</td></tr>').join('');
  const sideLinks = [...document.querySelectorAll('.side-toc a')];
  const sideTargets = sideLinks.map(a => byId(a.hash.slice(1))).filter(Boolean);
  if (sideTargets.length) {
    let queued = false;
    const syncToc = () => {
      queued = false;
      const y = innerHeight * 0.3;
      let current = null;
      for (const t of sideTargets) if (t.getBoundingClientRect().top <= y) current = t;
      sideLinks.forEach(a => a.toggleAttribute('aria-current', !!current && a.hash === '#' + current.id));
    };
    window.addEventListener('scroll', () => { if (!queued) { queued = true; requestAnimationFrame(syncToc); } }, {passive:true});
    syncToc();
  }
})();

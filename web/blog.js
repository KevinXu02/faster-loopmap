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
    'At ' + first.views + ' views, the speedup was ' + ratio(first.speedup) + ' for reconstruction and ' +
    ratio(first.total_speedup) + ' with startup included. At ' + last.views +
    ' views, the same comparison was ' + ratio(last.speedup) + ' and ' + ratio(last.total_speedup) +
    '. Starting Python and loading the weights took a larger share of the wait on shorter inputs.';
  const names = {study:'Berlin study',nyc_living_room:'NYC living room',ai_031_008:'Fountain court'};
  const ds = {eth3d:'ETH3D',scannetppv2:'ScanNet++ v2',tav2_wb:'TartanAir v2 WB'};
  const choose = byId('case');
  const cases = MEASURED.cases;
  for (const [i, r] of cases.entries()) {
    choose.add(new Option(names[r.scene]+' · '+r.views+' views',i,r.views===96,r.views===96));
  }
  const radios = [...document.querySelectorAll('[data-scope]')];
  const descriptions = {
    first_s:'The first inference after loading the weights, with a saved Triton cache. CPU RGB to cameras, depth and 3D points.',
    total_s:'Python startup, imports, model loading and first inference with a saved cache. Excludes RGB file I/O, scoring and output serialization.',
    cold:'The fused path starts with an empty Triton cache for one run. The other two bars use their three fresh-process medians. Node and filesystem startup can vary.'
  };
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
    byId('passes').textContent = keys.map(m=>row[m].passes).join(' / ')+' passes, in bar order';
    const metrics = label => keys.map(m=>row.quality[m][label].toFixed(3)).join(' / ');
    byId('case-accuracy').textContent='Camera AUC@3 (higher is better) '+metrics('auc')+'. Depth AbsRel in % (lower is better) '+metrics('depth')+'. Same order as the bars. '+(row.scene==='ai_031_008'?'Dense reference depth.':'Sparse COLMAP reference depth.');
    byId('boundary').textContent=descriptions[scope]+(scope==='first_s'?' For comparison, the earlier fused Stack with automatic attention dispatch took '+row.original.toFixed(2)+' s in its separate run.':'');
    radios.forEach(r=>r.setAttribute('aria-pressed',String(r.dataset.scope===scope)));
  }
  for (const r of radios) r.addEventListener('click',()=>{scope=r.dataset.scope;draw();});
  choose.addEventListener('change',draw);
  draw();
  const signed = x => (x>0?'+':x<0?'−':'')+Math.abs(x).toFixed(3);
  byId('rows').innerHTML=MEASURED.table.map(r=>'<tr><th scope="row">'+ds[r.ds]+'<small>'+r.views+' views · '+r.n+' sets</small></th><td>'+r.speed.toFixed(2)+'×</td><td>'+signed(r.auc)+'</td><td>'+signed(r.depth)+'</td></tr>').join('');
})();

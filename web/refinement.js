/* Equal scene weights. The selected iteration controls the readout below the plot. */
(() => {
  'use strict';
  const root = document.querySelector('#refinement');
  if (!root) return;
  const plot = root.querySelector('.rf-plot');
  const scores = root.querySelector('.rf-scores');
  const filter = root.querySelector('select');
  const buttons = root.querySelectorAll('button');
  const lines = [
    ['dense','Full search','#42536e','6 4'],
    ['head','By head','#00796b',''],
    ['hybrid','Hybrid','#2157d5',''],
    ['avg2','Grid ½','#ac480e',''],
    ['avg4','Grid ¼','#8753a0','4 3']
  ];
  let metric = 'auc3', step = 3, x0, stride;

  function select(i) {
    step = Math.max(0, Math.min(7, i));
    const {trace,n} = REFINEMENT[filter.value];
    const depth = metric === 'depth_pct';
    plot.querySelector('.rf-guide').setAttribute('x1', x0 + stride * step);
    plot.querySelector('.rf-guide').setAttribute('x2', x0 + stride * step);
    plot.querySelectorAll('[data-step]').forEach(g =>
      g.classList.toggle('rf-active', Number(g.dataset.step) === step));
    const heading = 'Iteration '+(step+1);
    const outcome = step ? 'Scenes with '+(depth?'lower error':'higher AUC')+' than at iteration '+step
                         : 'First prediction for each scene';
    plot.setAttribute('aria-valuenow', String(step+1));
    plot.setAttribute('aria-valuetext', heading);
    root.querySelector('.rf-step').textContent = heading;
    root.querySelector('.rf-change').textContent = outcome;
    scores.innerHTML = lines.map(([key,name,color,dash]) => {
      const s = trace[key][metric];
      const value = s.mean[step].toFixed(2)+(depth?'%':'');
      const count = step ? '<span>'+s.improved[step]+' / '+n+'</span>' : '';
      return '<div style="--series:'+color+'"><strong><i class="'+(dash?'rf-dash':'')+'"></i>'+name+
        '</strong><b>'+value+'</b>'+count+'</div>';
    }).join('');
  }

  function draw() {
    const {trace} = REFINEMENT[filter.value];
    const width = Math.floor(plot.clientWidth);
    if (width < 100) return;
    const depth = metric === 'depth_pct';
    const values = lines.flatMap(([m])=>trace[m][metric].mean);
    const spread = Math.max(...values) - Math.min(...values);
    const tick = [.1,.2,.25,.5,1,2,2.5,5,10,20].find(v=>v*5>=spread) || 25;
    const lo = Math.floor(Math.min(...values)/tick)*tick;
    const hi = Math.ceil(Math.max(...values)/tick)*tick;
    const h = width < 500 ? 220 : 255;
    const bottom = h-35;
    x0 = depth ? 51 : 36;
    stride = (width-x0-17)/7;
    const x = i=>x0+stride*i;
    const y = v=>bottom-(bottom-15)*(v-lo)/(hi-lo);
    let svg = '<svg viewBox="0 0 '+width+' '+h+'" aria-hidden="true">';
    for(let v=lo; v<=hi+1e-6; v+=tick) {
      const label = Number(v.toFixed(2))+(depth?'%':'');
      svg += '<path d="M'+x0+' '+y(v)+'H'+x(7)+'" stroke="#d8dfe9"/>'+
        '<text x="'+(x0-9)+'" y="'+(y(v)+5)+'" text-anchor="end">'+label+'</text>';
    }
    svg += '<line class="rf-guide" y1="6" y2="'+(bottom+6)+'" stroke="#8295b7" stroke-dasharray="3 3"/>';
    for(const [m,,color,dash] of lines) {
      const path = trace[m][metric].mean.map((v,i)=>x(i)+','+y(v)).join(' ');
      svg += '<polyline points="'+path+'" fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+dash+'"/>';
    }
    for(let i=0;i<8;i++) {
      svg += '<g data-step="'+i+'"><rect x="'+(x(i)-13)+'" y="'+(bottom+9)+'" width="26" height="25" rx="5"/>'+
        '<text x="'+x(i)+'" y="'+(bottom+27)+'" text-anchor="middle">'+(i+1)+'</text>';
      for(const [m,,color] of lines) {
        svg += '<circle cx="'+x(i)+'" cy="'+y(trace[m][metric].mean[i])+'" r="3" fill="'+color+'"/>';
      }
      svg += '</g>';
    }
    plot.innerHTML = svg+'</svg>';
    select(step);
  }
  function choose(e) {
    const i = Math.round((e.clientX - plot.getBoundingClientRect().left - x0)/stride);
    if (i !== step) select(i);
  }
  plot.addEventListener('pointermove', choose);
  plot.addEventListener('pointerdown',choose);
  plot.addEventListener('keydown',e=>{
    const keys = {ArrowDown:step-1,ArrowLeft:step-1,ArrowUp:step+1,ArrowRight:step+1,Home:0,End:7};
    if (Object.hasOwn(keys,e.key)) {
      e.preventDefault();
      select(keys[e.key]);
    }
  });
  buttons.forEach(b=>b.addEventListener('click',()=>{
    metric=b.value;
    buttons.forEach(el=>el.setAttribute('aria-pressed',String(el===b)));
    draw();
  }));
  filter.addEventListener('change',draw);
  new ResizeObserver(draw).observe(plot);
  draw();
})();

(() => {
  'use strict';
  const labels = {all:'All scenes',scannetppv2:'ScanNet++ v2',tav2_wb:'TartanAir v2 WB'};
  const fmt = x => x.toFixed(2);
  const ratio = x => fmt(x)+'×';
  const seconds = x => fmt(x)+' s';
  const tick = (x,y,value,anchor='middle',attrs='') =>
    `<text x="${x}" y="${y}" text-anchor="${anchor}" ${attrs}>${value}</text>`;

  function mount(root, data) {
    const groups = {all:data.points};
    for (const key of ['scannetppv2','tav2_wb']) {
      const subset = data.datasets?.[key]?.points;
      if (subset?.length) groups[key] = subset;
    }
    const sets = Object.values(groups);
    const top = Math.max(1,...sets.flatMap(points=>points.map(p=>p.speedup)));
    // Use the same zero and the same vertical scale when switching datasets.
    const step = top<=1.65 ? .25 : top<=3.3 ? .5 : Math.ceil(top/6);
    const maxY = step*Math.ceil(top*1.04/step);
    const low = Math.min(...data.points.map(p=>p.views));
    const high = Math.max(...data.points.map(p=>p.views));
    let points = groups.all, current=points.length-1, coords = [];
    root.lang='en';
    root.setAttribute('aria-label','Faster LoopMap speedup by view count');
    root.innerHTML=`
      <div class="sc-title">
        <strong>Speedup by view count</strong>
        <select aria-label="Filter speedup by dataset"></select>
      </div>
      <div class="sc-key">
        <span class="sc-speedup"><i></i>Ours</span>
        <span class="sc-stock"><i></i>1× LoopMap</span>
      </div>
      <div class="sc-chart" tabindex="0" role="slider" aria-label="Number of input views" aria-orientation="horizontal" aria-valuemin="${low}" aria-valuemax="${high}">
        <svg aria-hidden="true"></svg>
      </div>
      <div class="sc-readout">
        <div class="sc-choice">
          <button type="button" aria-label="Previous view count"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="M10 3 5 8l5 5"/></svg></button>
          <b></b>
          <button type="button" aria-label="Next view count"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="m6 3 5 5-5 5"/></svg></button>
        </div>
        <div class="sc-value sc-speedup"><b></b><small></small><em></em></div>
      </div>
      <details class="sc-check">
        <summary>Iterations and accuracy <span></span></summary>
        <dl>
          <div><dt>Mean iterations</dt><dd></dd></div>
          <div><dt>Camera AUC@3 ↑</dt><dd></dd></div>
          <div><dt>Depth AbsRel ↓</dt><dd></dd></div>
        </dl>

      </details>`;
    const find = s=>root.querySelector(s);
    const select = find('select');
    const chart = find('.sc-chart'), svg=chart.firstElementChild;
    const [prev,next] = root.querySelectorAll('.sc-choice button');
    const target = find('.sc-choice b');
    const readout = find('.sc-value');
    for (const [key,values] of Object.entries(groups)) {
      const count=values[0].scenes;
      select.add(new Option(key==='all'?`All ${count} scenes`:`${labels[key]} · ${count} scenes`,key));
    }

    function show(index) {
      current = Math.max(0,Math.min(points.length-1,index));
      const p = points[current];
      prev.disabled = current===0;
      next.disabled = current===points.length-1;
      target.textContent=`${p.views} views`;
      chart.setAttribute('aria-valuenow',p.views);
      const times=seconds(p.baseline_s)+' → '+seconds(p.faster_s);
      const wins=`${p.wins} of ${p.scenes} scenes faster`;
      readout.querySelector('b').textContent=ratio(p.speedup);
      readout.querySelector('small').textContent=times;
      readout.querySelector('em').textContent=wins;
      chart.setAttribute('aria-valuetext',`${p.views} views. ${ratio(p.speedup)}. ${times}. ${wins}.`);
      find('.sc-check summary span').textContent='at '+p.views+' views';
      const values = root.querySelectorAll('.sc-check dd');
      ['passes','auc3','absrel_pct'].forEach((field,i)=>{
        const val = prefix => p[prefix+field].toFixed(i===0?1:3)+(i===0?'':'%');
        values[i].textContent=val('baseline_')+' → '+val('faster_');
      });
      const marker = find('.sc-marker');
      if (!marker) return;
      marker.setAttribute('transform',`translate(${coords[current]},0)`);
      svg.querySelectorAll('[data-count]').forEach((group,j)=>{
        group.classList.toggle('sc-selected',j===current);
      });
    }

    function draw() {
      const width = Math.round(chart.getBoundingClientRect().width);
      if (!width) return;
      const small=width<550;
      const height = Math.round(Math.min(345,Math.max(242,width*.4)));
      const annotate = width>=740;
      const x0=small?39:annotate?65:51, x1=width-(small?16:annotate?30:69), y0=annotate?24:13, y1=height-51;
      const x = n=>x0+(x1-x0)*(n-low)/(high-low || 1);
      const y = k=>y1-(y1-y0)*k/maxY;
      coords=points.map(p=>x(p.views));
      svg.setAttribute('viewBox',`0 0 ${width} ${height}`);
      let content='';
      // Keep 1× visible even when the vertical ticks are more than 1× apart.
      const ticks = new Set([1]);
      for (let k=0;k<=maxY;k+=step) ticks.add(k);
      for (const k of ticks) {
        const line = k===1?'sc-reference':k===0?'sc-zero':'sc-grid';
        content+=`<path class="${line}" d="M${x0} ${y(k)}H${x1}"/>`;
        content+=tick(x0-8,y(k)+4,k+'×','end',k===1?'class="sc-one"':'');
      }
      content+=`<g class="sc-marker"><path d="M0 ${y0}V${y1}"/></g>`;
      const path=points.map((p,i)=>`${coords[i]} ${y(p.speedup)}`).join('L');
      content+=`<path class="sc-line sc-speedup" data-line="speedup" d="M${path}"/>`;
      points.forEach((p,i)=>{
        const xx=coords[i], a=y(p.speedup);
        content+=`<g data-count="${p.views}">
          <circle class="sc-speedup" cx="${xx}" cy="${a}" r="4"/>
          ${tick(xx,y1+20,p.views)}
        </g>`;
        if (annotate) {
          const labelX = i===0 ? xx+15 : xx;
          content+=tick(labelX,a-13,ratio(p.speedup),'middle','class="sc-label sc-speedup"');
        }
      });
      content+=tick((x0+x1)/2,height-5,'Input views','middle','class="sc-axis"');
      if (!small && !annotate) {
        const p = points[points.length-1];
        content+=tick(x1+10,y(p.speedup)+5,ratio(p.speedup),'start','class="sc-end sc-speedup"');
      }
      svg.innerHTML=content;
      show(current);
    }

    function point(e) {
      const x=e.clientX-chart.getBoundingClientRect().left;
      const closest=coords.reduce((best,item,j)=>Math.abs(item-x)<Math.abs(coords[best]-x)?j:best,0);
      if (closest!==current) show(closest);
    }
    chart.addEventListener('pointerdown',point);
    chart.addEventListener('pointermove',point);
    chart.addEventListener('keydown',e=>{
      if (e.key==='ArrowRight'||e.key==='ArrowUp') show(current+1);
      else if (e.key==='ArrowLeft'||e.key==='ArrowDown') show(current-1);
      else if (e.key==='Home') show(0);
      else if (e.key==='End') show(points.length-1);
      else return;
      e.preventDefault();
    });
    select.addEventListener('change',()=>{
      const views=points[current].views;
      points=groups[select.value];
      current=points.findIndex(p=>p.views===views);
      if (current<0) current=points.length-1;
      draw();
    });
    prev.addEventListener('click',()=>show(current-1));
    next.addEventListener('click',()=>show(current+1));
    draw();
    new ResizeObserver(draw).observe(chart);
  }
  if (typeof SCALING !== 'undefined' && SCALING.points?.length) {
    document.querySelectorAll('[data-scale]').forEach(root=>mount(root,SCALING));
  }
})();

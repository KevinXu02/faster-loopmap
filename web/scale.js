/* Two measured timing scopes over the same ordered view counts.
 * Load the classic script that defines SCALING before this file.
 */
(() => {
  'use strict';
  const labels = {all:'All scenes',scannetppv2:'ScanNet++ v2',tav2_wb:'TartanAir v2 WB'};
  const scopes = [
    {name:'RGB to 3D', id:'speedup', wins:'wins', median:'median_ratio', before:'baseline_s', after:'faster_s'},
    {name:'Including startup', id:'total_speedup', wins:'total_wins', median:'total_median_ratio', before:'total_baseline_s', after:'total_faster_s'}
  ];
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
    const top = Math.max(1,...sets.flatMap(points=>points.flatMap(p=>scopes.map(s=>p[s.id]))));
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
        ${scopes.map(s=>`<span class="sc-${s.id}"><i></i>${s.name}</span>`).join('')}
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
        ${scopes.map(s=>`<div class="sc-value sc-${s.id}"><span>${s.name}</span><b></b><small></small><em></em><em class="sc-median"></em></div>`).join('')}
      </div>
      <figcaption>Each line divides LoopMap’s mean time by OneShot’s mean time. The median uses each scene’s own speedup. The second line includes Python startup, imports and model loading.</figcaption>
      <details class="sc-check">
        <summary>Pass count and accuracy <span></span></summary>
        <dl>
          <div><dt>Mean passes</dt><dd></dd></div>
          <div><dt>Camera AUC@3 ↑</dt><dd></dd></div>
          <div><dt>Depth AbsRel ↓</dt><dd></dd></div>
        </dl>
        <p>LoopMap → OneShot. Local diagnostics on the timed inputs use relative camera poses and a single depth scale fitted to each camera trajectory. The separate MapAnything evaluation uses AUC@5 and point-cloud alignment.</p>
      </details>`;
    const find = s=>root.querySelector(s);
    const select = find('select');
    const chart = find('.sc-chart'), svg=chart.firstElementChild;
    const [prev,next] = root.querySelectorAll('.sc-choice button');
    const target = find('.sc-choice b');
    const readouts = Array.from(root.querySelectorAll('.sc-value'));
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
      let description=`${p.views} views across ${p.scenes} scenes.`;
      scopes.forEach((s,i)=>{
        const times=seconds(p[s.before])+' → '+seconds(p[s.after]);
        readouts[i].querySelector('b').textContent=ratio(p[s.id]);
        readouts[i].querySelector('small').textContent=times;
        const count=p[s.wins];
        const wins=Number.isInteger(count)?`${count} of ${p.scenes} scenes faster`:'';
        readouts[i].querySelector('em').textContent=wins;
        const middle='Median speedup '+ratio(p[s.median]);
        readouts[i].querySelector('.sc-median').textContent=middle;
        description+=' '+s.name+' '+ratio(p[s.id])+', '+times+'. '+wins+'. '+middle+'.';
      });
      chart.setAttribute('aria-valuetext',description);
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
      for (const s of scopes) {
        const path=points.map((p,i)=>`${coords[i]} ${y(p[s.id])}`).join('L');
        content+=`<path class="sc-line sc-${s.id}" data-line="${s.id}" d="M${path}"/>`;
      }
      points.forEach((p,i)=>{
        const xx=coords[i], a=y(p.speedup), b=y(p.total_speedup);
        content+=`<g data-count="${p.views}">
          <circle class="sc-speedup" cx="${xx}" cy="${a}" r="4"/>
          <rect class="sc-total_speedup" x="${xx-3.7}" y="${b-3.7}" width="7.4" height="7.4" rx="1"/>
          ${tick(xx,y1+20,p.views)}
        </g>`;
        if (annotate) {
          const labelX = i===0 ? xx+15 : xx;
          content+=tick(labelX,a+(a<=b?-13:25),ratio(p.speedup),'middle','class="sc-label sc-speedup"');
          content+=tick(labelX,b+(b<a?-13:25),ratio(p.total_speedup),'middle','class="sc-label sc-total_speedup"');
        }
      });
      content+=tick((x0+x1)/2,height-5,'Input views','middle','class="sc-axis"');
      if (!small && !annotate) {
        const p = points[points.length-1];
        const end=scopes.map(s=>({id:s.id, yy:y(p[s.id])})).sort((a,b)=>a.yy-b.yy);
        const extra=Math.max(0,(23-end[1].yy+end[0].yy)/2);
        end.forEach(({id,yy},i)=>{
          const dy=yy+(i===0?-extra:extra);
          content+=`<path class="sc-tail sc-${id}" d="M${x1+6} ${yy}L${x1+14} ${dy}"/>`;
          content+=tick(x1+18,dy+5,ratio(p[id]),'start',`class="sc-end sc-${id}"`);
        });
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

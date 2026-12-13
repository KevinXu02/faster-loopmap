/* The first row of each group is its control. All timings use fresh processes. */
(() => {
  'use strict';
  const {groups,tables} = MEASURED.components;
  const labels = {
    dense4:'LoopMap, 4 iterations', last8:'LoopMap, 8 iterations', adaptive:'LoopMap, up to 32',
    shared:'Same 25 for all', near:'25 per photo', merge:'Merge patches',
    flash4:'Separate programs', fused4:'Full search, fused',
    unprotected:'Sample all heads', unweighted:'No weight correction', head:'Selective sampling',
    'head+full':'By head','avg2+full':'Grid ½','avg4+full':'Grid ¼',
    hybrid:'Hybrid throughout', finish:'Hybrid + dense finish',
    all8:'Average iterations 3–8', stable8:'Stable average',
    last:'Camera exit, last pose', stable:'Camera exit + average',
    adaptive8:'LoopMap, up to 8', aitken:'Aitken', anderson:'Anderson', broyden:'Broyden',
    'hybrid-only':'Hybrid', 'focus-hybrid':'Full + Hybrid',
    'focus-pool':'Pool 7 layers', 'focus-grid4':'Full + grid ¼',
    'focus-grid8':'Full + grid ⅛',
    native:'Ours, no fusion', oneshot:'Ours', stack:'Default GPU setup'
  };
  const fixed = x=>x.toFixed(2);
  const speed = x=>fixed(x)+'×';
  const titles = {all:'All scenes',scannetppv2:'ScanNet++',tav2_wb:'TartanAir'};
  const cell = (s,cls='')=>'<td class="'+cls+'">'+s+'</td>';
  const row = (label,values)=>'<tr><th scope="row">'+label+'</th>'+values+'</tr>';
  const speedCell = x=>cell(speed(x),x>=1.005?'faster':x<.995?'slower':'');
  const signed = x=>Math.abs(x)<.0005?'0.000':(x>0?'+':'−')+Math.abs(x).toFixed(3);
  const count = x=>Number.isInteger(x)?String(x):x.toFixed(1);

  function mount(figure) {
    const section=figure.closest('section');
    const final=section.id==='total';
    const sampler=figure.hasAttribute('data-samplers');
    const mix=figure.hasAttribute('data-head-mix');
    const source=mix?MEASURED.headMix:sampler?REFINEMENT:groups;
    const keys=mix||sampler?Object.keys(source.all.methods):tables[section.id];
    const varying=mix||['stopping','loop','solvers','together','startup'].includes(section.id);
    const name=figure.getAttribute('aria-label')||section.querySelector('h2,h3').textContent;
    const filter=document.createElement('select');
    filter.setAttribute('aria-label','Choose dataset for '+name);
    const filters=mix?{all:'64 views · All',scannetppv2:'64 views · ScanNet++',
      tav2_wb:'64 views · TartanAir',tav2_wb_100:'100 views · TartanAir'}:titles;
    for (const [key,label] of Object.entries(filters)) {
      filter.add(new Option(label+' ('+(mix?source:groups)[key].n+')',key));
    }
    const tools=document.createElement('div');
    tools.className='comparison-tools';
    tools.append(filter);
    const toggle=document.createElement('button');
    toggle.type='button';
    toggle.setAttribute('aria-pressed','false');
    if(!final) tools.append(toggle);
    const table=document.createElement('table');
    table.setAttribute('aria-label',name);
    const thead=table.createTHead(), tbody=table.createTBody();
    figure.append(tools,table);
    let delta=false;
    function draw() {
      const ds=filter.value;
      if (final) {
        const points=(ds==='all'?SCALING:SCALING.datasets[ds]).points;
        thead.innerHTML='<tr><th scope="col">Views</th><th scope="col">LoopMap</th><th scope="col">Ours</th><th scope="col">Speedup</th></tr>';
        tbody.innerHTML=points.map(p=>row(p.views,
          cell(fixed(p.baseline_s)+' s')+cell(fixed(p.faster_s)+' s')+speedCell(p.speedup)
        )).join('');
        return;
      }
      const m=source[ds].methods, base=m[keys[0]];
      const mark=delta?'Δ ':'';
      const passes='<span class="long-label">Iterations</span><abbr class="short-label" title="Mean iterations">K</abbr>';
      const ratio='<span class="long-label">Speedup</span><span class="short-label">Speed</span>';
      const headings=['Method',...(varying?[passes]:[]),'Time ↓',ratio,mark+'AUC@3 ↑',mark+'Depth ↓'];
      thead.innerHTML='<tr>'+headings.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr>';
      toggle.textContent=delta?'Show scores':'Show changes';
      toggle.setAttribute('aria-pressed',String(delta));
      tbody.innerHTML=keys.map(k=>{
        const r=m[k];
        const compare=(key,direction)=>{
          const d=r[key]-base[key], diff=delta && r!==base;
          const value=delta?(diff?signed(d):'—'):r[key].toFixed(3)+(key==='depth_pct'?'%':'');
          return cell(value,diff&&Math.abs(d)>=.0005?(direction*d>0?'better':'worse'):'');
        };
        const label=mix&&k==='oneshot'?'By head':sampler?({fused4:'Full search',finish:'Hybrid'}[k]||labels[k]):labels[k];
        return row(label,(varying?cell(count(r.passes)):'')+
          cell(fixed(r.first_s)+'s')+speedCell(base.first_s/r.first_s)+
          compare('auc3',1)+compare('depth_pct',-1));
      }).join('');
    }
    filter.addEventListener('change',draw);
    toggle.addEventListener('click',()=>{delta=!delta; draw();});
    draw();
  }
  document.querySelectorAll('[data-comparison],[data-samplers],[data-head-mix]').forEach(mount);
})();

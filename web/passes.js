/* Inspect the same iteration on both sides without moving the observer. */
(() => {
  'use strict';
  const id = s=>document.getElementById(s);
  const movie=id('movie'), viewer=id('inspector'), slider=id('inspect-pass');
  const select=id('inspect-scene'), play=id('inspect-play'), zoom=id('inspect-zoom');
  const buttons=[...document.querySelectorAll('.film-switch button')];
  const prev=id('inspect-prev'), next=id('inspect-next');
  const rooms={nyc_living_room:'New York living room',study:'Berlin study',ai_031_008:'Fountain court'};
  const names=['LoopMap','Ours'], keys=['loopmap','faster'];
  const drive=typeof ROUTE!=='undefined'?ROUTE:null;
  if (drive) select.add(new Option('KITTI 00 drive','drive'));
  MEASURED.film.forEach((item,i)=>select.add(new Option(rooms[item.scene],i)));
  let timer, track, count=1, ready=false, zoomed=false, num=1, panels;
  const road=()=>select.value==='drive';
  const jumps=id('inspect-jumps');
  if(drive) {
    const [base,fast]=keys.map(key=>drive.methods[key]);
    const time=row=>row.seconds.at(-1);
    const last=row=>row.scores.at(-1);
    const ratio=(time(base)/time(fast)).toFixed(2);
    id('drive-finding').innerHTML='LoopMap’s route error fell from <strong>'+base.scores[0].ate_m.toFixed(2)+
      ' metres</strong> after the first iteration to <strong>'+base.scores[2].ate_m.toFixed(2)+
      ' metres</strong> after the third. Both methods ran all '+base.scores.length+
      ' iterations. Overall, our method ran <strong>'+ratio+'× faster</strong>.';
    id('drive-final').innerHTML=[base,fast].map((row,i)=>
      '<tr><th scope="row">'+names[i]+'</th><td>'+time(row).toFixed(1)+' s</td><td>'+
      last(row).ate_m.toFixed(2)+' m</td><td>'+last(row).auc5.toFixed(2)+'</td><td>'+
      last(row).depth_pct.toFixed(2)+'%</td></tr>').join('');
  }

  function panel(i) {
    const body=document.createElement('div');
    body.className='pass-panel';
    body.innerHTML='<div class="pass-name"><b>'+names[i]+'</b><span></span></div>'+
      '<div class="pass-window"><div class="pass-image"></div></div><div class="pass-scores"></div>';
    return body;
  }
  function routeGrid() {
    const all=[drive.reference,...keys.flatMap(k=>drive.methods[k].tracks)];
    let l=Infinity,r=-Infinity,t=Infinity,b=-Infinity;
    for(const line of all)for(const [x,y] of line) {
      l=Math.min(x,l);r=Math.max(x,r);t=Math.min(y,t);b=Math.max(y,b);
    }
    const scale=Math.min(552/(r-l),392/(b-t));
    return line=>line.map(([x,y])=>(300+(x-(r+l)/2)*scale).toFixed(2)+','+
                                  (216-(y-(b+t)/2)*scale).toFixed(2)).join(' ');
  }
  const path=drive?routeGrid():null;
  function choose() {
    stop();
    track=road()?drive:MEASURED.film[Number(select.value)];
    count=Math.max(...keys.map(k=>road()?track.methods[k].seconds.length:track.methods[k].length));
    slider.max=count;
    jumps.replaceChildren(...[...new Set([1,2,3,8,count])].filter(k=>k<=count).map(k=>{
      const btn=document.createElement('button');
      btn.type='button';
      btn.textContent='K = '+k;
      btn.dataset.pass=k;
      btn.addEventListener('click',()=>{stop();show(k);});
      return btn;
    }));
    viewer.classList.toggle('driving',road());
    id('inspect-hint').textContent=road()
      ? 'Compare iterations 1 and 3. A better reconstruction has smaller errors ↓ and a higher camera score ↑.'
      : 'Lower is better for all three errors. Rotation measures where the cameras point. Travel measures the direction between pairs of camera positions.';
    panels=keys.map((key,i)=>{
      const p=panel(i), img=p.querySelector('.pass-image');
      if(road()) {
        img.innerHTML='<svg viewBox="0 0 600 432" aria-label="Reference and estimated route" role="img">'+
          '<polyline stroke="#e0e3e9" stroke-width="4.5" points="'+path(drive.reference)+'"/>'+
          '<polyline stroke="currentColor" stroke-width="2.6" /></svg>';
      } else {
        const n=track.methods[key].length;
        for(let s=0;s<Math.ceil(n/16);s++) {
          const sheet=document.createElement('img');
          sheet.alt='';
          sheet.src='passes-'+select.value+'-'+key+'-'+s+'.webp';
          sheet.draggable=false;
          img.appendChild(sheet);
        }
      }
      return p;
    });
    id('inspect-panels').replaceChildren(...panels);
    ready=true;
    setZoom(false);
    show(1);
  }

  function show(pass) {
    num=Math.max(1,Math.min(pass,count));
    slider.value=num;
    for(const btn of jumps.children)btn.setAttribute('aria-pressed',String(Number(btn.dataset.pass)===num));
    viewer.querySelector('output').value='Iteration '+num+' / '+count;
    prev.disabled=num===1;
    next.disabled=num===count;
    panels.forEach((p,i)=>{
      const data=track.methods[keys[i]];
      const n=road()?data.seconds.length:data.length;
      const k=Math.min(num,n)-1;
      p.querySelector('.pass-name span').textContent='Iteration '+(k+1)+(k+1===n?' · Done':'');
      const img=p.querySelector('.pass-image');
      let time,values;
      if (road()) {
        img.querySelector('polyline:last-child').setAttribute('points',path(data.tracks[k]));
        const score=data.scores[k];
        time=data.seconds[k];
        values=[['Route error ↓',score.ate_m.toFixed(2)+' m'],['Camera score ↑',score.auc5.toFixed(2)],['Depth error ↓',score.depth_pct.toFixed(2)+'%']];
      } else {
        for(const [s,sheet] of [...img.children].entries()){
          sheet.hidden=s!==Math.floor(k/16);
          sheet.style.top=(-100*Math.floor((k%16)/4))+'%';
          sheet.style.left=(-100*(k%4))+'%';
        }
        const [seconds,turn,travel,depth]=data[k];
        time=seconds;
        values=[['Rotation error ↓',turn.toFixed(3)+'°'],['Travel error ↓',travel.toFixed(3)+'°'],['Depth error ↓',depth.toFixed(3)+'%']];
      }
      values.unshift(['Time ↓',time.toFixed(2)+' s']);
      p.querySelector('.pass-scores').innerHTML=values.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
    });
  }
  function setZoom(active){
    zoomed=active;
    zoom.setAttribute('aria-pressed',String(active));
    viewer.classList.toggle('zoomed',active);
    viewer.style.setProperty('--aim','50% 50%');
  }
  function focus(e){
    const view=e.target.closest('.pass-window');
    if(!zoomed||!view)return;
    const box=view.getBoundingClientRect();
    viewer.style.setProperty('--aim',100*(e.clientX-box.left)/box.width+'% '+100*(e.clientY-box.top)/box.height+'%');
  }
  id('inspect-panels').addEventListener('pointermove',focus);
  id('inspect-panels').addEventListener('pointerdown',focus);
  zoom.addEventListener('click',()=>setZoom(!zoomed));
  function stop(){clearInterval(timer);timer=null;play.textContent='Play iterations';}
  function mode(inspect){
    buttons.forEach((btn,i)=>btn.setAttribute('aria-pressed',String(i===Number(inspect))));
    viewer.hidden=!inspect;
    movie.hidden=inspect;
    id('timed-film').hidden=inspect;
    if(inspect){
      movie.pause();
      if(!ready)choose();
    }else stop();
  }
  buttons.forEach((btn,i)=>btn.addEventListener('click',()=>{
    mode(Boolean(i));
    history.replaceState(null,'',i?'#passes':'#film');
  }));
  function followHash(){
    if(location.hash==='#passes')mode(true);
    else if(location.hash==='#film'||location.hash==='#teaser')mode(false);
  }
  window.addEventListener('hashchange',followHash);
  select.addEventListener('change',choose);
  play.addEventListener('click',()=>{
    if(timer)return stop();
    if(num===count)show(1);
    play.textContent='Pause';
    timer=setInterval(()=>{show(num+1);if(num===count)stop();},850);
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  slider.addEventListener('input',()=>{stop();show(Number(slider.value));});
  prev.addEventListener('click',()=>{stop();show(num-1);});
  next.addEventListener('click',()=>{stop();show(num+1);});
  followHash();
})();

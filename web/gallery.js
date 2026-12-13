// The same virtual camera projects both sets of measured 3D points.
// Each scene loads independently. The geometry is decoded only on iteration changes.
(() => {
  "use strict";
  const gallery = document.getElementById("gallery");
  const find = selector => gallery.querySelector(selector);
  const slider = find("#gl-progress");
  const action = name => find('[data-act="' + name + '"]');
  const sceneButtons = [...gallery.querySelectorAll("[data-id]")];
  const axes = [...gallery.querySelectorAll("[data-axis]")];
  const panels = [...gallery.querySelectorAll(".gl-panel")].map((node,i) => ({
    node, method:i ? "faster" : "loopmap", color:i ? "#085bf7" : "#e62e37",
    canvas:node.querySelector("canvas"), ctx:node.querySelector("canvas").getContext("2d",{alpha:false}),
    label:node.querySelector("output"), metrics:node.querySelector(".gl-measures")
  }));
  const official = {kitti:"kitti-1024",lamar:"lamar-lin-512",spires:"spires-christchurch-256",berlin:"smerf-berlin-128"};
  const status = find("#gl-status");
  const cache = new Map();
  let d, turn=0, axis="time", yaw, elevation, zoom, panX, panY;
  let raf, timer, maxK, duration, visible=false, autoplay=false;
  const motion=matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (x, lo, hi) => Math.max(lo, Math.min(x,hi));
  const seconds = t => t.toFixed(2) + " s";
  const auc = s => s.viewer_auc5_pct ?? s.auc5;
  const fmt = x => x.toFixed(2);
  const signed = x => (x < 0 ? "−" : "+") + fmt(Math.abs(x));

  function resetView() {
    if (!d) return;
    yaw=d.yaw;
    elevation=d.elevation;
    zoom=1;
    panX=panY=0;
    schedule();
  }

  function schedule() {
    if (!raf) raf=requestAnimationFrame(() => {
      raf=0;
      if (!d) return;
      for (const p of panels) paint(p);
    });
  }

  // A depth buffer keeps the nearest point at each pixel. Draw calibrated
  // camera outlines on top so a wall cannot hide a misplaced camera.
  function paint(p) {
    const {canvas,ctx,cloud} = p;
    const aspect = canvas.clientWidth / Math.max(1,canvas.clientHeight);
    const W = clamp(Math.round(canvas.clientWidth * 1.8), 320, 1500);
    const H = Math.round(W / aspect);
    if (!Number.isFinite(H) || !H) return;
    if (!p.screen || canvas.width!==W || canvas.height!==H) {
      canvas.width=W; canvas.height=H;
      const image = ctx.createImageData(W,H);
      p.screen={image,rgba:new Uint32Array(image.data.buffer),z:new Float32Array(W*H)};
    }
    const {image,rgba,z} = p.screen;
    rgba.fill(0xfff5f1ed);
    z.fill(Infinity);
    const cx=W/2+W*panX, cy=H/2+H*panY;
    const dist=d.width*1.65;
    const size=Math.min(W,H*1.29)*1.65*zoom;
    const cos=Math.cos(yaw), sin=Math.sin(yaw);
    const up=Math.cos(elevation), down=Math.sin(elevation);

    if (cloud && find("#gl-cloud").checked) {
      const {xyz,rgb,count}=cloud;
      const r=clamp(Math.round(size/825/Math.sqrt(zoom)),1,5);
      for (let j=0;j<count*3;j+=3) {
        const x=xyz[j], y=xyz[j+1], h=xyz[j+2];
        const forward=sin*x+cos*y;
        const depth=dist+up*forward-down*h;
        if (depth<dist*.01) continue;
        const scale=size/depth;
        const u=Math.round(cx+scale*(cos*x-sin*y));
        const v=Math.round(cy-scale*(forward*down+up*h));
        if (u<r || u>=W-r || v<r || v>=H-r) continue;
        const c=0xff000000|(rgb[j+2]<<16)|(rgb[j+1]<<8)|rgb[j];
        for (let dy=-r;dy<=r;dy++){
          const edge=(dy===r || dy===-r) && r>1 ? r-1 : r;
          const mid=(v+dy)*W+u;
          for (let a=mid-edge;a<=mid+edge;++a) {
            if (depth>=z[a]) continue;
            z[a]=depth; rgba[a]=c;
          }
        }
      }
    }
    ctx.putImageData(image,0,0);
    const cameraPoint = (cam,i,x,y,l) => {
      const j=i*12;
      const X=cam[j+3]+l*(cam[j]*x+cam[j+1]*y+cam[j+2]);
      const Y=cam[j+7]+l*(cam[j+4]*x+cam[j+5]*y+cam[j+6]);
      const Z=cam[j+11]+l*(cam[j+8]*x+cam[j+9]*y+cam[j+10]);
      const f=sin*X+cos*Y, depth=dist+up*f-down*Z;
      if (depth<dist*.01) return null;
      return [cx+size*(cos*X-sin*Y)/depth,cy-size*(f*down+up*Z)/depth];
    };

    function cameras(cam, color, ref) {
      const line = Math.max(1.3,W/510);
      const t=d.frustum;
      ctx.lineJoin="round";ctx.lineCap="round";
      ctx.beginPath();
      if (d.id!=="berlin") {
        let start=true;
        for (let i=0;i<d.views;i++) {
          const pt=cameraPoint(cam,i,0,0,0);
          if(!pt){start=true;continue}
          if (start) ctx.moveTo(...pt);
          else ctx.lineTo(...pt);
          start=false;
        }
      }
      for (const i of d.ids) {
        const c=cameraPoint(cam,i,0,0,0);
        if (!c) continue;
        const corners=[[0,0],[d.w,0],[d.w,d.h],[0,d.h]].map(([u,v])=>cameraPoint(cam,i,u,v,t));
        if (corners.some(pt=>!pt)) continue;
        for(const corner of corners){ctx.moveTo(...c);ctx.lineTo(...corner)}
        ctx.moveTo(...corners[0]);
        for(const corner of corners.slice(1))ctx.lineTo(...corner);
        ctx.closePath();
      }
      ctx.strokeStyle="rgba(255,255,255,.67)";
      ctx.lineWidth=line*(ref?3.1:1.9);
      ctx.stroke();
      ctx.strokeStyle=color;
      ctx.lineWidth=line*(ref?1.95:1.12);
      ctx.stroke();
    }
    if (find("#gl-reference").checked) cameras(d.reference,"#253244",true);
    if (cloud && find("#gl-estimate").checked) cameras(cloud.cameras,p.color,false);
    if (!cloud) {
      ctx.fillStyle="#263551";
      ctx.font="bold "+Math.max(16,W/30)+"px Arial";
      ctx.textAlign="center";
      ctx.fillText("Waiting for iteration 1",W/2,H*.9);
    }
  }

  function update() {
    if (!d) return;
    const sameK = axis==="iteration";
    const value = +slider.value;
    find(".gl-playback output").textContent = sameK ?
      "Iteration " + value : seconds(value);
    slider.setAttribute("aria-valuetext",find(".gl-playback output").textContent);
    // Color comparable times only. In time mode both models share a clock,
    // so compare finish times. In iteration mode compare time to reach K.
    const times = panels.map(({method})=>{
      const steps=d.methods[method];
      return (sameK ? steps[Math.min(value,steps.length)-1] : steps.at(-1)).seconds;
    });
    let changed=false;
    for (const [i,p] of panels.entries()) {
      const steps=d.methods[p.method];
      const k=sameK ? Math.min(value,steps.length) :
        steps.filter(step=>step.seconds<=value+.00001).length;
      const done=k===steps.length;
      const delta=times[i]-times[1-i];
      const rank=delta<0?"fast":delta>0?"slow":"tie";
      const prefix=sameK ? "" : done ? "Done" : fmt(value)+" /";
      const clockLabel=(sameK?"Time to iteration "+k:"Finish time")+
        ", "+seconds(times[i])+(delta===0?"":delta<0?", faster":", slower");
      p.label.innerHTML='<span>K = '+k+'</span> <span class="gl-clock">'+
        prefix+' <strong class="clock-'+rank+'" title="'+clockLabel+'">'+
        seconds(times[i])+'</strong></span>';
      p.node.style.setProperty("--progress", (sameK ? k/steps.length :
        Math.min(1,value/times[i])));
      p.node.dataset.clock=rank;
      if (p.k===k) continue;
      changed=true;
      p.k=k;
      p.cloud=k ? d.decode(p.method,k-1) : null;
      const score=steps[k-1]?.scores;
      if (!score) {
        p.metrics.innerHTML="<span>Computing the first iteration</span>";
        continue;
      }
      const depth=score.depth_pct ?? score.depth_abs_rel*100;
      const extra = Number.isFinite(depth) ?
        "Depth error ↓ <b>"+fmt(depth)+"%</b>" :
        "Route error ↓ <b>"+fmt(score.ate_m)+" m</b>";
      p.metrics.innerHTML="<span>Camera AUC@5 ↑ <b>"+fmt(auc(score))+
        "</b></span><span>"+extra+"</span>";
    }
    if (changed) schedule();
  }

  function setAxis(value, position) {
    axis=value;
    const k=axis==="iteration";
    axes.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.axis===axis)));
    slider.min=k?1:0;
    slider.max=k?maxK:Math.ceil(duration*100)/100;
    slider.step=k?1:"any";
    slider.setAttribute("aria-label",k?"Iteration":"Seconds since inference started");
    slider.value=position;
    update();
  }

  function pause() {
    autoplay=false;
    clearInterval(timer);
    timer=null;
    action("play").setAttribute("aria-pressed","false");
    action("play").textContent="Play";
  }

  function load(id) {
    if (window.LOOP_CLOUDS?.[id]) return Promise.resolve(window.LOOP_CLOUDS[id]);
    if (!cache.has(id)) {
      const script=document.createElement("script");
      script.src="cloud-"+id+".js?v=window31";
      const pending=new Promise((resolve,reject)=>{
        script.onload=()=>{
          script.remove();
          const data=window.LOOP_CLOUDS?.[id];
          data?resolve(data):reject();
        };
        script.onerror=()=>{script.remove();reject()};
        document.head.appendChild(script);
      });
      cache.set(id,pending.catch(err=>{cache.delete(id);throw err}));
    }
    return cache.get(id);
  }

  function moveScene(offset) {
    const index=sceneButtons.findIndex(b=>b.getAttribute("aria-pressed")==="true");
    const i=(index+offset+sceneButtons.length)%sceneButtons.length;
    pick(sceneButtons[i].dataset.id);
  }
  action("prev").onclick=()=>moveScene(-1);
  action("next").onclick=()=>moveScene(1);

  async function pick(id) {
    const ticket=++turn;
    const iteration=d && axis==="iteration" ? Number(slider.value) : 1;
    pause();
    sceneButtons.forEach(b=>b.setAttribute("aria-pressed",String(b.dataset.id===id)));
    status.hidden=false;
    status.textContent="Loading the 3D reconstruction…";
    find(".gl-stage").setAttribute("aria-busy","true");
    find("#gl-caption").textContent="";
    const link=find("#gl-link");
    link.href="https://facebookresearch.github.io/loopmap/#lc-"+official[id];
    try {
      const next=await load(id);
      if (ticket!==turn) return;
      d=next;
      panels.forEach(p=>{p.k=-1;p.cloud=null});
      const {loopmap:base,faster:ours}=d.methods;
      maxK=Math.max(base.length,ours.length);
      const a=base.at(-1),b=ours.at(-1);
      duration=Math.max(a.seconds,b.seconds);
      resetView();
      const firstPair=Math.max(base[0].seconds,ours[0].seconds);
      setAxis(axis,axis==="iteration"?Math.min(maxK,iteration):firstPair);
      const site={kitti:"KITTI 00",berlin:"SMERF Berlin",lamar:"LaMAR LIN",spires:"Christ Church 02"}[id];
      const extra=id==="berlin" ? " Depth uses sparse reference points." :
        id==="kitti" ? " Depth uses the car’s laser measurements." :
        " Route error measures camera position error in metres.";
      find("#gl-caption").innerHTML="<b>"+site+"</b> ran <b>"+fmt(a.seconds/b.seconds)+
        "× faster</b> with Ours. The final camera score changed by "+
        signed(auc(b.scores)-auc(a.scores))+" points."+extra;
      find(".gl-stage").setAttribute("aria-busy","false");
      status.hidden=true;
      gallery.dataset.current=id;
      autoplay=axis==="time" && !motion.matches;
      startIfVisible();
    } catch (err) {
      if (ticket!==turn) return;
      status.textContent="Could not open this scene. Select its photo to retry.";
      console.error(err);
    }
  }

  function zoomBy(m) {
    zoom=clamp(zoom*m,.3,20);
    schedule();
  }
  for (const p of panels) {
    const canvas=p.canvas;
    const drag=new Map();
    canvas.oncontextmenu=e=>e.preventDefault();
    canvas.addEventListener("pointerdown",e=>{
      canvas.setPointerCapture(e.pointerId);
      drag.set(e.pointerId,[e.clientX,e.clientY]);
    });
    canvas.addEventListener("pointermove",e=>{
      const prev=drag.get(e.pointerId);
      if (!prev) return;
      const dx=e.clientX-prev[0],dy=e.clientY-prev[1];
      const next=[e.clientX,e.clientY];
      drag.set(e.pointerId,next);
      if(drag.size>1){
        const pt=[...drag.entries()].find(([id])=>id!==e.pointerId)[1];
        const dist=a=>Math.hypot(a[0]-pt[0],a[1]-pt[1]);
        zoomBy(dist(next)/Math.max(1,dist(prev)));
      } else if (e.shiftKey || e.buttons===2) {
        panX+=dx/canvas.clientWidth;
        panY+=dy/canvas.clientHeight;
      } else {
        yaw+=dx*.009;
        elevation=clamp(elevation+dy*.009,-1.56,1.56);
      }
      schedule();
    });
    canvas.addEventListener("lostpointercapture",e=>drag.delete(e.pointerId));
    canvas.ondblclick=resetView;
    canvas.addEventListener("wheel",e=>{
      if (!e.ctrlKey && !e.shiftKey && !gallery.classList.contains("gl-max")) return;
      e.preventDefault();
      zoomBy(Math.exp(-e.deltaY*.003));
    },{passive:false});
    canvas.onkeydown=e=>{
      switch (e.key) {
        case "ArrowLeft":yaw-=.12;break;
        case "ArrowRight":yaw+=.12;break;
        case "ArrowUp":elevation=Math.min(1.56,elevation+.12);break;
        case "ArrowDown":elevation=Math.max(-1.56,elevation-.12);break;
        case "+":case "=":zoomBy(1.2);break;
        case "-":zoomBy(1/1.2);break;
        case "Home":resetView();break;
        default:return;
      }
      e.preventDefault();schedule();
    };
    new ResizeObserver(schedule).observe(canvas);
  }
  function expand() {
    const expanded=gallery.classList.toggle("gl-max");
    action("expand").textContent=expanded?"Close":"Expand";
    action("expand").setAttribute("aria-label",expanded?"Close expanded viewer":"Expand viewer");
    schedule();
  }
  document.addEventListener("keydown",e=>{
    if(e.key==="Escape" && gallery.classList.contains("gl-max"))expand();
  });
  action("expand").onclick=expand;
  action("home").onclick=resetView;
  action("in").onclick=()=>zoomBy(1.3);
  action("out").onclick=()=>zoomBy(1/1.3);
  slider.oninput=()=>{pause();update()};
  action("end").onclick=()=>{pause();slider.value=slider.max;update()};
  axes.forEach(b=>b.onclick=()=>{
    if (!d || axis===b.dataset.axis) return;
    pause();
    const k=panels[0].k;
    setAxis(b.dataset.axis,axis==="iteration"?d.methods.loopmap[k-1].seconds:Math.max(k,1));
  });
  gallery.querySelectorAll("input[type=checkbox]").forEach(box=>box.onchange=schedule);
  action("play").onclick=()=>{
    if (!d || timer) return pause();
    autoplay=false;
    if (+slider.value>=+slider.max) slider.value=slider.min;
    action("play").setAttribute("aria-pressed","true");
    action("play").textContent="Pause";
    update();
    timer=setInterval(()=>{
      const delta=axis==="iteration"?1:duration/125;
      slider.value=Math.min(+slider.max,+slider.value+delta+.0000001);
      if (+slider.value>=+slider.max) pause();
      update();
    },axis==="iteration"?410:105);
  };
  // The teaser starts once, only while the reconstruction is in view.
  function startIfVisible(){
    if (autoplay && visible && !timer && !document.hidden) action("play").click();
  }
  function suspend(){
    if (timer) {pause(); autoplay=true;}
  }
  new IntersectionObserver(([entry])=>{
    visible=entry.intersectionRatio>=.4;
    if (visible) startIfVisible(); else suspend();
  },{threshold:[0,.4]}).observe(find(".gl-stage"));
  document.addEventListener("visibilitychange",()=>{
    if(document.hidden) suspend(); else startIfVisible();
  });
  sceneButtons.forEach(button=>button.onclick=()=>pick(button.dataset.id));
  const observer=new IntersectionObserver(entries=>{
    if (entries.some(e=>e.isIntersecting)) {
      observer.disconnect();
      if (!turn) moveScene(0);
    }
  },{rootMargin:"250px"});
  observer.observe(gallery);
})();

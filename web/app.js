"use strict";
const $ = id => document.getElementById(id);
const uniq = items => [...new Set(items)];
const map = (arr, fn) => arr.map(fn).join("");
const esc = v => String(v).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const studies = {
  scale:"加速曲线",
  ...(BENCH.rows.some(r=>r.study==="full")?{full:"MapAnything 全量"}:{}),
  paired:"64 视图配对", oneshot:"Ours 精度",combined:"稳定平均消融",chains:"组合版长序列", gate:"提前退出", sparse:"稀疏加速", camera:"相机平均", room:"房间与长链",
  long:"长序列", trace:"迭代轨迹", runtime:"固定轮数测速", paper:"论文 TDX · 23"
};
const names = {
  oneshot:"Ours",stack:"Faster LoopMap · Stack", "adaptive-gate-last":"提前退出 + 仅末轮",
  adaptive:"LoopMap", "adaptive-stable":"自适应 + 稳定平均", stable:"固定 8 轮 + 稳定平均",
  "adaptive-gate":"提前退出 + 稳定平均", dense:"LoopMap", head:"Head", hybrid:"Hybrid",
  "adaptive-32":"LoopMap", "adaptive-stable-32":"自适应 + 稳定平均",
  "adaptive-fused-32":"自适应 + 稳定 + Fused",
  "default-32":"LoopMap", "last-adaptive":"LoopMap", "stable-adaptive":"自适应 + 稳定平均",
  "fused-8":"平均 3–8 + Fused"
};
const titles = {
  full:"MapAnything · 上限 32 轮",
  paired:"四种方法的配对精度",
  oneshot:"Ours · 质量与预热后速度",chains:"Stack · 同卡长序列", combined:"Stack 与稳定平均消融", gate:"自适应停机与提前退出", sparse:"相同 4 轮上限", camera:"平均窗口对照", room:"单次深度解码",
  long:"真实长序列", trace:"SMERF 难度分组", runtime:"固定 4 轮", paper:"论文报告值 · TDX"
};
const opts = {
  full:[["all","全部 8 档"],["long","16–100 视图"],...[16,24,32,50,100].map(n=>[n,n+" 视图"])],
  gate:[[16,"16 视图"],[64,"64 视图 · 难例"]],
  sparse:[16,24,32,50,100].map(n=>[n,n+" 视图"]),
  room:[["ber","Berlin · 96"],["nyc","NYC · 64"],["hyp","Hypersim · 64"],["chain","长链 · 128"]],
  long:[[4,"上限 4 轮"],[8,"上限 8 轮"],[32,"上限 32 轮"]],
  trace:[["hard","困难 · r ≥ 7"],["easy","简单 · r ≤ 2"],["long","长序列 · N ≥ 64"],["all","全部"]]
};
opts.chains=[[32,"上限 32 轮"],[4,"上限 4 轮"]];
opts.oneshot = opts.combined = opts.camera = opts.gate;
const labels={
  a1:["@1",2,1],a3:["@3",3,1],a5:["@5",3,1],a30:["@30",2,1],far5:["远对 @5",2,1],far3:["远对 @3",2,1],
  t:["时间 (s)",3,-1],x:["加速",2,1],k:["轮数",2,0],gate:["早退",0,0],used:["平均轮数",2,0],
  depth:["Rel %",3,-1],di:["Inl %",2,1],point:["Rel %",3,-1],pi:["Inl %",2,1],
  ray:["Ray °",3,-1],ate:["ATE",3,-1],mem:["峰值 GiB",2,-1],reserved:["预留 GiB",2,-1]
};
const roomNames={living_room:"Living room",study:"Study",bedroom:"Bedroom",nyc_music_bedroom:"Music bedroom",
  nyc_living_room:"Living room",nyc_bedroom:"Bedroom",nyc_kitchen_dining:"Kitchen & dining",nyc_office:"Office",
  berlin_chain:"Berlin chain",nyc_chain:"NYC chain"};
const method=m=>{
  if(names[m])return names[m];
  let [type,n]=m.split("-");
  return ({last:"末次 ",fixed:"末次 ",all:"平均 3–",camera:"平均 3–",last3:"平均 "+(n-2)+"–",stable:"稳定平均 · "}[type]||"")+n;
};
const order={
  full:["adaptive","oneshot"],
  paired:["adaptive","adaptive-gate-last","adaptive-gate","oneshot"],
  oneshot:["adaptive","oneshot"],
  combined:["adaptive","adaptive-gate-last","adaptive-gate","stack"],
  gate:["adaptive","adaptive-stable","stable","adaptive-gate"],
  sparse:["dense","head","hybrid"],
  camera:["adaptive-32","last-5","all-5","last-8","all-8","last3-8","stable-8","last-32","all-32","last3-32","stable-32","adaptive-stable-32","adaptive-fused-32"],
  room:["default-32","fixed-5","camera-5","fixed-6","camera-6","fixed-7","camera-7","fixed-8","camera-8","fused-8"]
};
const text = {
  paired:["35 个场景各取 64 张不同图像，四种方法使用相同顺序，上限 32 轮。"],
  oneshot:['16 视图，48 个场景各 2 组。此表为连续推理，<a href="blog.html#startup">首调实测见计时器</a>。','64 视图，3 个困难场景各 4 组。此表为连续推理，<a href="blog.html#startup">首调实测见计时器</a>。'],
  chains:["两种方法在同一张 GPU 上交替测试，先预热，再取 3 次中位数。"],
  combined:["48 个场景各取 2 组，所有方法均允许 32 轮。两种稠密早退方案的停机轮数完全一致。","3 个困难场景各 4 组。点开逐场景差异，检查相机和深度退化。"],
  gate:["48 个场景各取 2 组新输入，每个方法最多 32 轮。","3 个困难场景各取 4 组新输入，检验提前退出是否保留后期收益。"],
  sparse:["48 个场景，每场景 10 组。Head 和 Hybrid 都可以提前停止。"],
  camera:["48 个场景各取 2 组输入，对比相机末次预测、平均和算子融合。","3 个场景各取 4 组输入，比较相同轮数下不同平均窗口的影响。"],
  room:["按房间分别列出结果。每格耗时为预热后 3 次完整推理的中位数。"],
  long:["所有方法使用相同的迭代上限，表中列出实际执行轮数。"],
  trace:["相同 32 轮轨迹离线回放。先去重，再按城市分别统计。此组只评相机。"],
  runtime:["624 × 416 合成 RGB，关闭提前停机。每个形状单次计时，含首次编译开销。"],
  paper:["论文原表混合了不同视图数，仅作参考，无法筛出 16+ 子集。"]
};
const notes={
  full:"Δ 为 Ours 减去 LoopMap，百分数的差以百分点计。早退列只统计触发相机停机规则的组数。加速为配对样本的总耗时之比。",
  paired:"轮数为每场景均值，早退列统计触发相机停机规则的场景数。两种稠密早退策略的停机轮数和原始深度完全相同。",
  oneshot:"本版使用稠密首尾轮次、中间分头采样、融合算子、稳定平均、动态停机和一次深度解码。禁用 cuDNN 注意力以减少进程首次调用的准备耗时。此处仍沿用相同的 MapAnything 预热计时协议。",
  chains:"此表对照 Stack 与同卡原版，计时包含 CPU 到 GPU 的图像传输，深度参考来自稀疏 COLMAP 轨迹。不同于首次调用优化版。",
  combined:"组合版首尾使用稠密注意力，中间按头采样。早退列记录相机规则触发次数，组合版触发后再做一次稠密修正。消融只改变早退时的相机输出与后续探测开销，均仅解码一次深度。",
  gate:"第 5–31 轮逐轮检查。若连续两次相机变化足够小，且当前残差 ≤ 0.8 且不超过上轮的 1.1 倍，即提前停止。其余沿用原版规则。早退列只统计额外触发的次数。每组仅在最终解码一次深度。",
  sparse:"Head 按注意力头采样，Hybrid 在最后一轮恢复稠密注意力。两者都使用融合算子。展示的五种视图数合计 2,400 组配对输入。",
  camera:"平均前先对齐相机坐标系与尺度。稳定平均只使用连续变化较小的末段。所有平均方案仅使用最后一轮深度。此处与提前退出实验使用不同采样种子。",
  room:"SMERF 为稀疏参考深度，Hypersim 为稠密参考深度。原版自适应上限为 32 轮。时间包含 CPU 到 GPU 传输，长链远对按图距离最高一成划分，含并列。",
  long:"Berlin Living room 用于选择受保护的注意力头。每组耗时取预热后三次中位数。上限 32 轮时，提前停止可能占据大部分加速收益。",
  trace:"r 表示共视图半径。远对为图距离最高一成的相机对，含并列。ATE 为相似变换对齐后的归一化中心误差 × 100。两个城市校准集去重后展示 134 组至少 16 视图的输入。",
  runtime:"时间包含四次推理和最终解码。显存峰值包含模型权重。合成输入只测速度与显存，不提供精度。",
  paper:"来源为 LoopMap 论文附录表 15 和表 26–49 中的 TDX 列。此处只比较原版 LoopMap 的四种迭代配置，单独标出 4 轮到 32 轮的分数变化。"
};
const isWai=()=>["full","paired","oneshot","combined","gate","sparse","camera"].includes(study);
const hasTiming=()=>study!=="paired";
let compact=matchMedia("(max-width:620px)").matches;
let study,view,ds,delta,focusMethod,focusMetric,sortOrder,exportRows,exportHeaders;
const select=(key,title,values,current)=>`<label>${title}<select id="${key}">${map(values,([v,s])=>`<option value="${esc(v)}" ${String(v)===String(current)?"selected":""}>${esc(s)}</option>`)}</select></label>`;
const tabs=(key,list,val)=>`<div class="segment">${map(list,([v,s])=>`<button data-${key}="${v}" type="button" aria-pressed="${String(v)===String(val)}">${s}</button>`)}</div>`;
// Assign the same ScanNet++ number across studies, filters and sort orders.
const scanNames=new Map(uniq(BENCH.rows.filter(r=>r.ds==="ScanNet++ v2"&&r.scene)
  .map(r=>r.scene)).sort().map((s,i)=>[s,"场景 "+String(i+1).padStart(2,"0")]));
const humanScene=s=>scanNames.get(s)||roomNames[s]||s;
function reset(){
  let name=location.hash.slice(1);
  study=Object.hasOwn(studies,name)?name:"scale";
  view=study==="sparse"?100:opts[study]?.[0][0];
  delta=false;ds="*";focusMetric="a5";sortOrder="worst";focusMethod=null;
  $("sections").innerHTML=map(Object.keys(studies),s=>`<a href="#${s}" ${s===study?'aria-current="page"':""}>${studies[s]}</a>`);
  const active=$("sections").querySelector("[aria-current]");
  if(active.offsetLeft+active.offsetWidth>innerWidth||$("sections").scrollLeft)$("sections").scrollLeft=active.offsetLeft-35;
  render();
}
function subset(){
  return BENCH.rows.filter(r=>{
    if(r.study!==study)return false;
    if(study==="room")return ({ber:r.v===96,nyc:r.v===64&&r.ds==="SMERF NYC",hyp:r.ds==="Hypersim",chain:r.v===128})[view];
    if(["long","chains"].includes(study))return r.cap===view;
    return view==null||r.v===view;
  });
}
function cols(full=false){
  if(!full&&compact){
    if(!hasTiming())return [["Pose",["a5"]],["Depth",["depth"]],["K",["k"]]];
    if(study==="trace")return [["AUC ↑",["a5","far5"]],["K",["k"]]];
    if(study==="runtime")return [["Runtime",["t","x"]]];
    return [["Pose",["a5"]],["Depth",["depth"]],["Speed",["x"]]];
  }
  if(study==="trace")return [["Pose AUC ↑",["a1","a3","a5","a30","far5"]],["Geometry",["ate"]],["Iterations",["k","used"]]];
  if(study==="runtime")return [["Runtime",["t","x"]],["Memory",["mem","reserved"]]];
  if(!isWai())return [["Pose AUC ↑",["a3","a5",...(view==="chain"||["long","chains"].includes(study)&&view!==4?["far3"]:[])]],["Geometry",["ate","depth"]],["Inference",["k","t","x","mem"]]];
  const inference=["k"];
  if(["full","paired","gate","combined","oneshot"].includes(study))inference.push("gate");
  if(hasTiming())inference.push("t","x");
  return [["Pose",["a5","ate","ray"]],["Depth",["depth","di"]],["Point map",["point","pi"]],["Inference",inference]];
}
function groupTitle(r){
  if(isWai())return r.ds;
  if(study==="trace")return r.ds;
  if(study==="runtime")return r.v+" frames";
  return r.ds+" · "+humanScene(r.scene)+" · "+r.v+" views";
}
function groupLegend(r){
  if(study==="paired")return `${r.n} 个场景`;
  if(study==="full")return `${r.n} 组输入　${r.timed} 组计时　${r.sets_with_repeats} 组含重复图像`;
  if(isWai())return `${r.n} 组输入　${r.timed} 组计时`;
  if(study==="trace")return r.n+" 组";
  return "";
}
function fullSummary(rows){
  const groups=rows.filter(r=>!r.scene);
  const base=groups.filter(r=>r.m==="adaptive");
  const count=k=>base.reduce((s,r)=>s+r[k],0).toLocaleString("en-US");
  const seconds=m=>groups.filter(r=>r.m===m).reduce((s,r)=>s+r.t*r.timed,0);
  const ours=seconds("oneshot");
  const speed=ours?(seconds("adaptive")/ours).toFixed(2)+"×":"—";
  const sizes=({all:"全部 8 档（2、4、8、16、24、32、50、100 视图）",long:"5 档（16、24、32、50、100 视图）"})[view]||view+" 视图";
  const scenes=rows.filter(r=>r.scene&&r.m==="adaptive").length;
  return `<strong>${titles.full}</strong>　${sizes}，共 ${scenes} 个场景，每场景每档 10 组。
    <span class="full-stats"><span>配对输入 <strong>${count("n")}</strong> 组</span>
    <span>预热后计时 <strong>${count("timed")}</strong> 组</span><span>总加速 <strong>${speed}</strong></span></span>
    <span class="full-repeat">${count("sets_with_repeats")} 组含重复图像，${count("repeated_inputs")} 组与同一场景先前采样的图像及顺序完全相同。两类均保留。</span>`;
}
function rank(values,direction,precision){
  if(!direction)return ()=>"";
  const fmt=v=>Number(v.toFixed(precision));
  let sorted=uniq(values.filter(Number.isFinite).map(fmt)).sort((a,b)=>(b-a)*direction);
  return v=>!Number.isFinite(v)||sorted.length<2?"":fmt(v)===sorted[0]?"best":(sorted.length>=2&&fmt(v)===sorted[1]?"second":"");
}
function signed(v,p){
  return (Number(v.toFixed(p))>0?"+":"")+Number(v.toFixed(p)).toFixed(p);
}
function cell(r,b,k,rows,sep,diffRow=false){
  const [title,p,dir]=labels[k],v=r[k];
  let cls=sep?"sep ":"",s="";
  const comparable=k!=="x"&&k!=="gate";
  if(v==null||diffRow&&!comparable)return `<td class="${cls}na">—</td>`;
  if((delta||diffRow)&&comparable){
    let diff=v-b[k];
    if(r===b){s="基准";cls+=" zero";}
    else{s=signed(diff,p);cls+=!Number(diff.toFixed(p))?"zero":dir===0?"":diff*dir>0?"up":"down";}
  }else{
    if(study!=="full")cls+=rank(rows.map(q=>q[k]),dir,p)(v);
    s=v.toFixed(p)+(k==="x"?"×":"");
    if(k==="gate"&&!["oneshot","stack","adaptive-gate","adaptive-gate-last"].includes(r.m))s="—";
  }
  const diff=(delta||diffRow)&&comparable&&r!==b;
  const label=diff?`Δ ${method(r.m)} − ${method(b.m)}`:method(r.m);
  return `<td class="${cls}" title="${esc(label)} · ${title}　${diff?signed(v-b[k],5):v.toFixed(5)}">${s}</td>`;
}
function addCsvRow(name,r,base,keys){
  const values=keys.map(k=>{
    if(k==="x")return base.t&&r.t?base.t/r.t:null;
    if(k==="gate"&&hasTiming()&&!["oneshot","stack","adaptive-gate","adaptive-gate-last"].includes(r.m))return null;
    return r[k];
  });
  const repeats=study==="full"?[r.sets_with_repeats,r.repeated_inputs]:[];
  exportRows.push([name,r.m,r.n,...(hasTiming()?[r.timed]:[]),...repeats,...values]);
}
function render(){
  const chart = study==="scale";
  $("scaling").hidden=!chart;
  $("results").hidden=$("detail").hidden=chart;
  $("download").title=chart?"导出当前数据集的七档耗时、加速倍数、轮数和精度":"导出当前分组的原始值与所选方法的逐场景结果";
  if(chart)return;
  const rows=subset(),versions=opts[study];
  document.body.classList.toggle("compact",compact&&study!=="paper");
  const dsList=uniq(rows.map(r=>r.ds));
  const showDS=isWai()||study==="trace";
  const dataset=showDS?select("dataset","数据集",[["*","全部数据集"],...dsList.map(s=>[s,s])],ds):"";
  const selected=rows.filter(r=>ds==="*"||r.ds===ds);
  const full=study==="full";
  const display=full?[["0","原值 + 差值"],["1","仅看差值"]]:[["0","原始值"],["1","对原版差值"]];
  $("controls").innerHTML=`<div class="filters">${versions?tabs("version",versions,view):""}${dataset}</div>
    <div class="group-tools">${study!=="paper"?'<button id="compact" type="button">'+(compact?"全部列":"精简列")+'</button>':""}${study==="paper"?select("paperorder","排序",[["alpha","数据集"],["delta","改善幅度"],["value","自适应得分"]],sortOrder):tabs("delta",display,+delta)}</div>`;
  $("explanation").innerHTML=full?fullSummary(selected):`<strong>${titles[study]}</strong>　${text[study][view===64?1:0]||text[study][0]}`;
  $("legend").innerHTML=delta||full?'<span><i class="better"></i>改善</span><span><i class="worse"></i>退化</span>':'<span><i class="best"></i>最优</span><span><i class="second"></i>次优</span>';
  $("note").innerHTML=notes[study]+(isWai()?" ATE 为对齐后的相机中心平均误差 × 100，Rel 越小越好，Inl 阈值为 1.03。":"")+
    (delta&&!full?" 差值为当前方法减去原版，百分数以百分点计。"+(hasTiming()?"加速仍显示倍数。":"早退仍显示场景数。"):"");
  if(study==="paper"){renderPaper();return;}
  let groups=new Map();
  for(let r of selected){
    if(isWai()&&r.scene)continue;
    let title=groupTitle(r);
    if(!groups.has(title))groups.set(title,[]);
    groups.get(title).push({...r});
  }
  const schema=cols(),keys=schema.flatMap(b=>b[1]);
  let head=`<thead><tr><th rowspan="2" class="name">Method</th>${map(schema,([name,fields])=>`<th class="band sep" colspan="${fields.length}">${name}</th>`)}</tr>
   <tr>${map(schema,([name,fields])=>map(fields,(k,i)=>`<th class="${i?"":"sep"}">${k==="a5"&&name==="Pose"?"AUC@5":labels[k][0]}${name.startsWith("Pose AUC")?"":labels[k][2]===1?" ↑":labels[k][2]===-1?" ↓":""}</th>`))}</tr></thead>`;
  const csvKeys=cols(true).flatMap(b=>b[1]);
  exportRows=[];exportHeaders=["group","method","sets",...(hasTiming()?["timed_sets"]:[]),...(full?["sets_with_repeats","repeated_inputs"]:[]),...csvKeys];
  const body=map([...groups],([name,g])=>{
    let priority=order[study]||[];
    if(priority.length)g.sort((a,b)=>priority.indexOf(a.m)-priority.indexOf(b.m));
    const b=g[0];
    for(const r of g)if(r.t)r.x=b.t/r.t;
    let label=`<tr class="dataset"><th scope="rowgroup" colspan="${keys.length+1}"><span><b>${esc(name)}</b><small>${groupLegend(b)}</small></span></th></tr>`;
    const cells=(r,diffRow=false)=>map(schema,([_,fields])=>map(fields,(k,i)=>cell(r,b,k,g,!i,diffRow)));
    const scores=map(g,r=>{
      addCsvRow(name,r,b,csvKeys);
      return `<tr><th class="name" scope="row">${method(r.m)}</th>${cells(r)}</tr>`;
    });
    return label+scores+(full&&!delta?`<tr class="diff-row"><th class="name" scope="row">Δ 差值</th>${cells(g[1],true)}</tr>`:"");
  });
  $("table").innerHTML=`<div class="sheet" tabindex="0" aria-label="横向滚动结果表"><table>${head}<tbody>${body}</tbody></table></div>`;
  if(isWai())renderDetails(selected,csvKeys);
  else $("detail").innerHTML="";
}
function renderDetails(rows,csvKeys){
  let methods=uniq(rows.map(r=>r.m)).sort((a,b)=>order[study].indexOf(a)-order[study].indexOf(b));
  const base=methods.shift();
  if(!methods.includes(focusMethod))focusMethod=({full:"oneshot",paired:"oneshot",oneshot:"oneshot",combined:"stack",gate:"adaptive-gate",camera:"stable-8"})[study]||"head";
  const fields=[["a5","AUC@5"],["depth","Depth Rel %"],["point","Point Rel %"],["di","Depth Inl %"],["pi","Point Inl %"]];
  if(hasTiming())fields.push(["t","耗时 (s)"]);
  if(!hasTiming()||study==="full")fields.push(["ate","ATE"],["ray","Ray °"]);
  const k=focusMetric,dir=labels[k][2];
  const byScene=new Map(rows.filter(r=>r.scene&&r.m===base).map(r=>[r.ds+r.scene,r]));
  const data=rows.filter(r=>r.scene&&r.m===focusMethod).map(r=>{
    const b=byScene.get(r.ds+r.scene);
    const change=b[k]!=null&&r[k]!=null?r[k]-b[k]:null;
    return {r,b,change};
  }).sort((a,b)=>{
    if(sortOrder==="name")return humanScene(a.r.scene).localeCompare(humanScene(b.r.scene));
    if(a.change===null)return 1;
    if(b.change===null)return -1;
    return (a.change-b.change)*dir*(sortOrder==="best"?-1:1);
  });
  const max=Math.max(.000001,...data.map(d=>Math.abs(d.change)));
  const score=x=>x==null?"—":x.toFixed(3);
  const title=fields.find(f=>f[0]===k)[1];
  let body=map(data,({r,b,change})=>{
    const flag=change*dir>0?"up":"down";
    const amount=50*Math.abs(change)/max;
    const a=change===null?"—":signed(change,3);
    const left=change>0?50:50-amount;
    const last=hasTiming()
      ?`<td>${r.t&&b.t?(b.t/r.t).toFixed(2)+"×":"—"}</td>`
      :`<td>${b.k} → ${r.k}</td><td>${r.gate?"是":"否"}</td>`;
    return `<tr><th class="name" scope="row">${esc(humanScene(r.scene))}</th><td>${r.ds}</td><td>${r.n}</td>${study==="full"?"<td>"+r.timed+"</td>":""}
       <td>${score(b[k])}</td><td>${score(r[k])}</td>
       <td class="${Number(a)?flag:"zero"}">${a}</td>
       <td class="barcol"><span class="track"><i class="${flag}" style="width:${amount}%;left:${left}%"></i></span></td>
       ${last}</tr>`;
  });
  $("detail").innerHTML=`<div class="detailhead"><div><h2>逐场景差异</h2>
    <p class="fine">${data.length} 个场景 · <span class="up">绿色表示改善</span>，<span class="down">红色表示退化</span>。零线左侧为负值。</p></div>
    <div class="group-tools">${select("focus","方法",methods.map(m=>[m,method(m)]),focusMethod)}
    ${select("metric","指标",fields,focusMetric)}
    ${select("sort","排序",[["worst","退化优先"],["best","改善优先"],["name","场景名称"]],sortOrder)}</div></div>
    <div tabindex="0" class="sheet detail-table" aria-label="逐场景结果"><table><thead><tr><th class="name">场景</th><th>数据集</th><th>组数</th>${study==="full"?"<th>计时组数</th>":""}
       ${study==="full"?"<th>LoopMap · "+title+"</th><th>Ours · "+title+"</th>":"<th>原版</th><th>"+title+"</th>"}<th>差值</th><th style="text-align:center">−　 0　 +</th>${hasTiming()?"<th>加速</th>":"<th>轮数</th><th>早退</th>"}</tr></thead><tbody>${body}</tbody></table></div>
       <p class="fine">${hasTiming()?"每行比较同一场景、相同图像顺序下的均值。加速仅使用配对计时，首次运行未计时的样本仍参与精度统计。":"轮数按原版 → 所选方法显示。早退表示所选方法触发了相机停机规则。"} CSV 保留原始场景 ID。</p>`;
  for(const {r:row,b} of data)for(const r of [b,row]){
    addCsvRow(r.ds+" / "+r.scene,r,b,csvKeys);
  }
}
function renderPaper(){
  const rows=[...BENCH.paper];
  if(sortOrder==="delta")rows.sort((a,b)=>b[6]-b[5]-a[6]+a[5]);
  if(sortOrder==="value")rows.sort((a,b)=>b[7]-a[7]);
  exportHeaders=["dataset","scenes","max_views","sets","auc5_k1","auc5_k4","auc5_k32","auc5_adaptive","source_table","auc5_diff_32_4"];
  exportRows=rows.map(row=>[...row,+(row[6]-row[5]).toFixed(1)]);
  const base="https://arxiv.org/html/2612.10865v1";
  const body=map(rows,r=>{
    const [name,scenes,views,count]=r,values=r.slice(4,8);
    const diff=r[6]-r[5],cls=diff>0?"up":diff<0?"down":"zero";
    const color=rank(values,1,1);
    return `<tr><th class="name" scope="row"><a href="${base}#A16.T${r[8]===26?26:r[8]-(r[8]%2===0?1:0)}" target="_blank" rel="noopener" title="Table ${r[8]}">${esc(name)}</a></th>
      <td>${scenes}</td><td>${views}</td><td>${count.toLocaleString("en-US")}</td>
      ${map(values,(v,i)=>`<td class="${i?"":"sep "}${color(v)}">${v.toFixed(1)}</td>`)}
      <td class="sep ${cls}">${signed(diff,1)}</td></tr>`;
  });
  $("table").innerHTML=`<div class="sheet" tabindex="0"><table class="paper"><thead><tr><th class="name" rowspan="2">Dataset</th><th class="band" colspan="3">TDX inputs</th><th class="band sep" colspan="4">LoopMap · Pose AUC@5 ↑</th><th class="band sep">Δ AUC</th></tr><tr><th>场景</th><th>最大 N</th><th>组数</th><th class="sep">K = 1</th><th>K = 4</th><th>K = 32</th><th>自适应</th><th class="sep">32 − 4</th></tr></thead><tbody>${body}</tbody></table></div>`;
  $("detail").innerHTML="";
  $("note").innerHTML=`<a href="${base}#A12" target="_blank" rel="noopener">LoopMap · TDX 协议及各数据集附录</a>　${notes.paper} 这张表按行标记最优和次优。`;
}
function download(){
  if(study==="scale"){
    const dataset=$("scaling").querySelector("select").value;
    const {points}=dataset==="all"?SCALING:SCALING.datasets[dataset];
    const fields=Object.keys(points[0]);
    exportHeaders=["dataset",...fields];
    exportRows=points.map(p=>[dataset,...fields.map(k=>p[k])]);
  }
  const encode=x=>'"'+String(x??"").replaceAll('"','""')+'"';
  const csv=[exportHeaders,...exportRows].map(row=>row.map(encode).join(",")).join("\r\n");
  const url=URL.createObjectURL(new Blob(["\ufeff",csv],{type:"text/csv;charset=utf-8"}));
  const a=document.createElement("a");
  a.href=url;a.download="loopmap-"+study+(view?"-"+view:"")+".csv";a.click();
  setTimeout(()=>URL.revokeObjectURL(url),5000);
}
$("download").onclick=download;
$("controls").addEventListener("click",event=>{
  const b=event.target.closest("button");if(!b)return;
  if(b.id==="compact")compact=!compact;
  if(b.dataset.version!=null){
    view=opts[study].find(([k])=>String(k)===b.dataset.version)[0];
    if(!subset().some(r=>r.ds===ds))ds="*";
  }
  if(b.dataset.delta!=null)delta=b.dataset.delta==="1";
  render();
});
document.addEventListener("change",event=>{
  const {id,value}=event.target;
  if(id==="dataset")ds=value;
  else if(id==="focus")focusMethod=value;
  else if(id==="metric")focusMetric=value;
  else if(id==="sort"||id==="paperorder")sortOrder=value;
  else return;
  render();
  $(id)?.focus({preventScroll:true});
});
matchMedia("(max-width:620px)").addEventListener("change",e=>{compact=e.matches;render()});
window.addEventListener("hashchange",reset);
reset();
